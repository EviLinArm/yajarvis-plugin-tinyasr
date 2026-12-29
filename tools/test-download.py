"""Test panel downloads via the public SDK. --live uses the two pinned HTTPS URLs."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import select
import socket
from socketserver import StreamRequestHandler, ThreadingTCPServer
import tempfile
import threading
import time

module = importlib.util.spec_from_file_location("provider_rpc", Path(__file__).with_name("test-provider.py"))
rpc_tools = importlib.util.module_from_spec(module)
module.loader.exec_module(rpc_tools)
RPC, panel = rpc_tools.RPC, rpc_tools.panel

HOSTS = {"huggingface.co", "us.aws.cdn.hf.co"}
USER = b"test@user"
PASSWORD = b"test:/password"


class SocksHandler(StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(20)
        version, count = self.rfile.read(2)
        assert version == 5 and 2 in self.rfile.read(count)
        self.wfile.write(b"\x05\x02")
        version, count = self.rfile.read(2)
        user = self.rfile.read(count)
        password = self.rfile.read(self.rfile.read(1)[0])
        if version != 1 or (user, password) != (USER, PASSWORD):
            self.server.rejected += 1
            self.wfile.write(b"\x01\x01")
            return
        self.wfile.write(b"\x01\x00")
        assert self.rfile.read(4) == b"\x05\x01\x00\x03", "SOCKS must resolve a hostname"
        host = self.rfile.read(self.rfile.read(1)[0]).decode("ascii")
        port = int.from_bytes(self.rfile.read(2), "big")
        assert host in HOSTS and port == 443
        self.server.destinations.append(host)
        if not self.server.forward:
            self.wfile.write(b"\x05\x04\x00\x01\x00\x00\x00\x00\x00\x00")
            return
        with socket.create_connection((host, port), timeout=10) as upstream:
            self.wfile.write(b"\x05\x00\x00\x01\x00\x00\x00\x00\x00\x00")
            sockets = (self.connection, upstream)
            while True:
                readable, _, _ = select.select(sockets, [], [], 20)
                if not readable:
                    return
                for source in readable:
                    data = source.recv(65536)
                    if not data:
                        return
                    destination = upstream if source is self.connection else self.connection
                    destination.sendall(data)


class Socks(ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, forward):
        super().__init__(("127.0.0.1", 0), SocksHandler)
        self.forward = forward
        self.rejected = 0
        self.destinations = []

    def reply(self, password=PASSWORD):
        return {"result": {"socks": f"127.0.0.1:{self.server_address[1]}",
                           "user": USER.decode(), "pass": password.decode(), "udp": False}}


def await_message(rpc, text, seconds=25):
    return rpc.wait_for_status(lambda status: text in status["message"], seconds=seconds)


def assert_empty(path):
    assert not list(path.glob("tinyasr-v2-*"))
    assert not list(path.glob(".tinyasr-v2-*-*"))


def probe_rejections(binary):
    # Match the completed request, not the initial route label in weights-status.
    errors = [
        ({"result": {}}, "Включите VPN"),
        ({"result": {"error": "do-not-echo-error"}}, "Маршрут недоступен. Проверьте Сеть"),
        ({"result": {"unexpected": True}}, "Маршрут недоступен. Проверьте Сеть"),
        ({"error": "do-not-echo-permission"}, "Маршрут недоступен. Проверьте Сеть"),
    ]
    for response, expected in errors:
        with tempfile.TemporaryDirectory() as directory:
            with RPC(binary, directory, {"vpn_only": True}, False, lambda _: response) as rpc:
                panel(rpc, "install-weights")
                assert "do-not-echo" not in await_message(rpc, expected)["message"]
                assert rpc.network_calls == 1
            assert_empty(Path(directory))
    with tempfile.TemporaryDirectory() as directory:
        with RPC(binary, directory, await_ready=False, network=lambda _: {"result": {}}) as rpc:
            assert "Напрямую" in panel(rpc, "check-download-route")
            assert rpc.network_calls == 1


def probe_installer_lock(binary):
    if os.name != "posix":
        return
    import fcntl

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        with (path / ".tinyasr-v2.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with RPC(binary, path, await_ready=False, network=lambda _: {"result": {}}) as rpc:
                panel(rpc, "install-weights")
                await_message(rpc, "Другая установка уже идёт")
                assert rpc.network_calls == 1
                assert_empty(path)


def run_proxy(binary, live):
    result = {}
    with Socks(live) as proxy:
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            # Deliberately fail if the downloader uses a proxy from the process environment.
            env = dict(os.environ, HTTPS_PROXY="http://127.0.0.1:1", ALL_PROXY="http://127.0.0.1:1", NO_PROXY="*")
            with tempfile.TemporaryDirectory() as directory:
                with RPC(binary, directory, {"vpn_only": True}, False,
                         lambda _: proxy.reply(b"wrong-password"), env) as rpc:
                    panel(rpc, "install-weights")
                    await_message(rpc, "Не удалось скачать веса")
                    assert proxy.rejected == 2 and not proxy.destinations
                assert_empty(Path(directory))
            with tempfile.TemporaryDirectory() as directory:
                if not live:
                    with RPC(binary, directory, {"vpn_only": True}, False, lambda _: proxy.reply(), env) as rpc:
                        panel(rpc, "install-weights")
                        await_message(rpc, "Не удалось скачать веса")
                        assert proxy.destinations == ["huggingface.co"] * 2
                    assert_empty(Path(directory))
                    return {"socks_domain_connections": len(proxy.destinations), "proxy_auth_rejections": proxy.rejected}
                for marker, first_routes in (("redirect", 2), ("second_file", 3)):
                    proxy.destinations.clear()
                    settings = {"vpn_only": marker == "second_file"}
                    def lost_route(index):
                        return proxy.reply() if index <= first_routes else {"result": {}}
                    with RPC(binary, directory, settings, False, lost_route, env) as rpc:
                        panel(rpc, "install-weights")
                        await_message(rpc, "Маршрут загрузки изменился" if marker == "redirect" else "Включите VPN", seconds=90)
                        assert rpc.network_calls == first_routes + 1
                    assert_empty(Path(directory))
                    assert proxy.destinations == ["huggingface.co", "us.aws.cdn.hf.co"][:first_routes - 1]
                    result[f"proxy_connections_before_{marker}_failure"] = len(proxy.destinations)
                proxy.destinations.clear()
                data = Path(directory)/"jarvisd/plugins/tinyasr-classic/data"
                data.mkdir(parents=True)
                store = data/"models.tmp"
                start = time.monotonic()
                with RPC(binary, data, {"vpn_only": True}, False, lambda _: proxy.reply(), env) as rpc:
                    assert "Через VPN YaJarvis" in panel(rpc, "check-download-route")
                    panel(rpc, "install-weights")
                    assert "уже идёт" in panel(rpc, "install-weights")
                    assert await_message(rpc, "Стандартные веса применены", seconds=200)["ready"]
                    result["proxied_install_seconds"] = round(time.monotonic() - start, 3)
                    result["socks_domain_connections"] = len(proxy.destinations)
                    result["network_rpc_calls"] = rpc.network_calls
                    assert proxy.destinations == ["huggingface.co", "us.aws.cdn.hf.co"] * 2
                    assert PASSWORD.decode() not in panel(rpc, "weights-status")
                assets = json.loads((rpc_tools.ROOT / "model-manifest.json").read_text())["assets"]
                cache, = store.glob("tinyasr-v2-*")
                assert (cache/".owner").read_text().startswith("tinyasr-classic/weights/")
                assert (data/"model-info.json").is_file()
                assert not any(p.stat().st_size > 8192 for p in data.rglob("*") if store not in p.parents and not p.is_symlink())
                for asset in assets:
                    with (cache / asset["file"]).open("rb") as file:
                        assert hashlib.file_digest(file, "sha256").hexdigest() == asset["sha256"]
                with RPC(binary, data, {"vpn_only": True}) as rpc:
                    panel(rpc, "install-weights")
                    assert await_message(rpc, "Проверенные стандартные веса уже активны")["ready"]
                    assert rpc.network_calls == 0
                    rpc.call("uninstall")
                assert not store.exists()
        finally:
            proxy.shutdown()
            thread.join()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    binary = args.binary.resolve()
    probe_rejections(binary)
    probe_installer_lock(binary)
    results = run_proxy(binary, args.live)
    if args.direct:
        with tempfile.TemporaryDirectory() as directory:
            start = time.monotonic()
            data = Path(directory)/"jarvisd/plugins/tinyasr-classic/data"
            data.mkdir(parents=True)
            with RPC(binary, data, await_ready=False, network=lambda _: {"result": {}}) as rpc:
                panel(rpc, "install-weights")
                assert await_message(rpc, "Стандартные веса применены", seconds=200)["ready"]
                assert (data/"model-info.json").is_file()
                results["direct_install_seconds"] = round(time.monotonic() - start, 3)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
