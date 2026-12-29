"""Black-box SDK check using only the versioned public messages."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


class RPC:
    def __init__(self, binary, assets, settings=None, await_ready=True, network=None, env=None):
        self.await_ready = await_ready
        self.started = time.perf_counter()
        self.stderr = tempfile.TemporaryFile()
        self.proc = subprocess.Popen([str(binary), str(assets)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.stderr, env=env)
        self.replies = queue.Queue()
        self.send_lock = threading.Lock()
        self.network = network
        self.network_calls = 0
        self.id = 0
        self.settings = settings or {}
        self.reader = threading.Thread(target=self.receive, daemon=True)
        self.reader.start()

    def receive(self):
        try:
            while frame := self.proc.stdout.read(4):
                size = struct.unpack("<I", frame)[0]
                if not 0 < size <= 4 << 20:
                    raise ValueError("bad frame size")
                message = json.loads(self.proc.stdout.read(size))
                if message.get("method") == "network":
                    self.network_calls += 1
                    reply = self.network(self.network_calls) if self.network else {"error": "network denied"}
                    self.send(dict(id=message["id"], **reply))
                else:
                    self.replies.put(message)
        except (OSError, ValueError, struct.error) as error:
            self.replies.put(error)

    def __enter__(self):
        assert self.call("init", dict(api=2, settings=self.settings))["api"] == 2
        self.init_ms = (time.perf_counter() - self.started) * 1000
        if self.await_ready:
            self.wait_for_status(lambda status: status.get("ready"))
        return self

    def wait_for_status(self, predicate, seconds=20):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            status = self.call("panel.action", {"action": "weights-status"})
            if predicate(status):
                return status
            time.sleep(0.02)
        raise AssertionError("Timed out waiting for model state")

    def send(self, message):
        payload = json.dumps(message, separators=(",", ":")).encode()
        with self.send_lock:
            self.proc.stdin.write(struct.pack("<I", len(payload)) + payload)
            self.proc.stdin.flush()

    def call(self, method, params=None, error=None):
        self.id += 1
        self.send(dict(id=self.id, method=method, params=params))
        reply = self.replies.get(timeout=45)
        assert isinstance(reply, dict) and reply["id"] == self.id, reply
        if error:
            assert error in reply["error"], reply
        else:
            assert "result" in reply, reply
            return reply["result"]

    def __exit__(self, kind, value, traceback):
        try:
            if kind is None:
                self.call("shutdown")
                self.proc.stdin.close()
                assert self.proc.wait(timeout=8) == 0
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.reader.join(timeout=2)
            self.stderr.seek(0)
            self.diagnostics = [json.loads(line) for line in self.stderr.read().splitlines() if line.startswith(b"{")]
            self.stderr.close()


def offer(session, model, version=1):
    return dict(session=session, version=version, format="pcm_s16le", rate=16000, channels=1,
                max_frame_samples=1600, max_samples=736000, model=model, language="ru")


def feed_silence(rpc, session, samples, block):
    start = time.monotonic()
    for offset in range(0, samples, block):
        delay = start + offset / 16000 - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        count = min(block, samples - offset)
        audio = base64.b64encode(bytes(2 * count)).decode("ascii")
        reply = rpc.call("stt.stream.feed", dict(session=session, offset=offset, samples=count, pcm=audio))
        assert reply == dict(session=session, received=offset + count), reply


def silent_turn(rpc, session, language="ru"):
    start = dict(offer(session, ""), language=language)
    assert rpc.call("stt.stream.open", start)["status"] == "ready"
    feed_silence(rpc, session, 913, 319)
    assert rpc.call("stt.stream.end", dict(session=session, samples=913))["text"] == ""


def panel(rpc, action):
    return rpc.call("panel.action", {"action": action})["message"]


def live_settings_test(binary, assets, defaults):
    with tempfile.TemporaryDirectory() as path:
        data = Path(path)
        for name in ("en-ru-uk.tzf", "silero_vad.onnx"):
            shutil.copyfile(assets / name, data / name)
        alternate = data / "alternate.tzf"
        shutil.copyfile(data / "en-ru-uk.tzf", alternate)
        digest = hashlib.sha256(alternate.read_bytes()).hexdigest()
        damaged = data / "damaged.tzf"
        damaged.write_bytes(b"bad model")
        with RPC(binary, data) as rpc:
            pid = rpc.proc.pid
            status = panel(rpc, "weights-status")
            assert "en-ru-uk.tzf" in status and "2" in status and "768 мс" in status
            rpc.call("stt.stream.open", offer(1, ""))
            feed_silence(rpc, 1, 16000, 640)
            rpc.call("configure", {"threads": 1.0, "vad_pause_ms": 640.0})
            assert "Дождитесь" in panel(rpc, "apply-weights")
            rpc.call("stt.stream.end", dict(session=1, samples=16000))
            settings = {"threads": 1, "vad_pause_ms": 640, "asr_file": alternate.name, "asr_sha256": digest}
            rpc.call("configure", settings)
            assert "ждут применения" in panel(rpc, "weights-status")
            assert "Веса применены" in panel(rpc, "apply-weights")
            assert "alternate.tzf" in panel(rpc, "weights-status")
            rpc.call("stt.stream.open", offer(2, "en-ru-uk"))
            feed_silence(rpc, 2, 16000, 640)
            rpc.call("stt.stream.end", dict(session=2, samples=16000))

            rpc.call("configure", dict(settings, asr_sha256="0" * 64))
            assert "bad_weight_hash" in panel(rpc, "apply-weights")
            rpc.call("configure", dict(settings, asr_file=damaged.name,
                                       asr_sha256=hashlib.sha256(damaged.read_bytes()).hexdigest()))
            assert "model_load_failed" in panel(rpc, "apply-weights")
            assert "Активные веса — alternate.tzf" in panel(rpc, "weights-status")
            rpc.call("configure", dict(settings, asr_file="../alternate.tzf"))
            assert "без каталога" in panel(rpc, "apply-weights")
            silent_turn(rpc, 3)

            rpc.call("configure", defaults)
            assert "Веса применены" in panel(rpc, "apply-weights")
            assert "768 мс" in panel(rpc, "weights-status")
            silent_turn(rpc, 4)
            assert rpc.proc.pid == pid and rpc.proc.poll() is None
        decodes = [(event["threads"], event["vad_pause_ms"]) for event in rpc.diagnostics
                   if event["event"] == "stt_done"]
        assert decodes == [(2, 768), (1, 640), (1, 640), (2, 768)], decodes

        with RPC(binary, data, {"threads": 3, "vad_pause_ms": 896}) as restarted:
            status = panel(restarted, "weights-status")
            assert "реплики — 3" in status and "896 мс" in status


def test_languages(binary, assets):
    with RPC(binary, assets, {"language": "profile"}) as rpc:
        assert "прошла" in panel(rpc, "self-test")
        for session, locale in enumerate(("ru-RU", "ru_RU", " UK_ua ", "en-US", ""), 1):
            silent_turn(rpc, session, locale)
        rpc.call("stt.stream.open", dict(offer(6, ""), language="de-DE"), error="unsupported_language")
        rpc.call("configure", {"language": "uk"})
        assert rpc.call("stt.stream.open", dict(offer(7, ""), language="en-US"))["status"] == "ready"
        rpc.call("configure", {"language": "en"})
        rpc.call("stt.stream.cancel", {"session": 6})
        feed_silence(rpc, 7, 913, 319)
        assert rpc.call("stt.stream.end", dict(session=7, samples=913))["text"] == ""
        assert "язык uk" in panel(rpc, "weights-status")
        silent_turn(rpc, 8)
        assert "язык en" in panel(rpc, "weights-status")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    binary, assets = args.binary.resolve(), args.assets.resolve()
    manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
    model = next(field for field in manifest["settings"] if field["key"] == "stt_model")
    assert model["type"] == "select" and model["options"] == [model["default"]] == ["en-ru-uk"]
    defaults = {field["key"]: field["default"] for field in manifest["settings"]}
    assert manifest["provides"] == ["stt", "stt_stream"]
    assert defaults == dict(stt_model="en-ru-uk", threads=2, vad_pause_ms=768,
                            asr_file="en-ru-uk.tzf", asr_sha256="", vad_file="silero_vad.onnx",
                            vad_sha256="", language="ru", storage="auto", vpn_only=False,
                            quality="fast", dictionary="", normalize_units=False, quiet_speech=False)
    samples = 16000
    with RPC(binary, assets) as rpc:
        for invalid in [offer(1, "", 2), dict(offer(1, ""), rate=8000),
                        dict(offer(1, ""), channels=2), dict(offer(1, ""), max_frame_samples=1601)]:
            rpc.call("stt.stream.open", invalid, error="unsupported_stream_offer")
        rpc.call("stt.stream.open", offer(1, "unknown-model"), error="unsupported_model")
        assert rpc.call("stt.stream.open", offer(1, "")) == dict(status="ready", session=1, version=1)
        rpc.call("stt.stream.feed", dict(session=1, offset=1, samples=1, pcm="AAA="),
                 error="unexpected_offset_or_session")
        rpc.call("stt.stream.feed", dict(session=1, offset=0, samples=1, pcm="AA=="), error="invalid_pcm")
        rpc.call("stt.stream.cancel", dict(session=1))
        rpc.call("stt.stream.cancel", dict(session=1))
        rpc.call("stt.stream.end", dict(session=1, samples=0), error="unknown_session")
        for session, block in enumerate((1, 319, 320, 512, 640, 777, 1600), 2):
            rpc.call("stt.stream.open", offer(session, model["default"]))
            count = 701 if block == 1 else samples
            feed_silence(rpc, session, count, block)
            end = dict(session=session, samples=count)
            assert rpc.call("stt.stream.end", end) == dict(**end, text="")
            rpc.call("stt.stream.end", end, error="unknown_session")
    assert sum(item["event"] == "stt_ready" for item in rpc.diagnostics) == 1
    with tempfile.TemporaryDirectory() as missing, RPC(binary, missing, await_ready=False) as unloaded:
        unloaded.wait_for_status(lambda state: "missing_weights" in state["message"])
        unloaded.call("stt.stream.open", offer(1, model["default"]), error="missing_weights")
        for name in ("en-ru-uk.tzf", "silero_vad.onnx"):
            shutil.copyfile(assets / name, Path(missing) / name)
        assert "Веса применены" in panel(unloaded, "apply-weights")
        silent_turn(unloaded, 2)
    # Missing user files must not hide the working local fallback or prompt a download.
    with RPC(binary, assets, {"asr_file": "absent.tzf", "asr_sha256": "0" * 64}) as fallback:
        status = panel(fallback, "weights-status")
        assert "Активные веса — en-ru-uk.tzf" in status
        assert "не применены" in status and "missing_weights" not in status
        assert fallback.network_calls == 0
        fallback.call("configure", defaults)
        assert "не применены" not in panel(fallback, "weights-status")
    live_settings_test(binary, assets, defaults)
    test_languages(binary, assets)
    print("Passed: seven PCM fragment sizes, languages, model selection, cancellation and missing weights.")
    print("Passed: per-turn settings, idle weight reload, rejected files, rollback and defaults in the same process.")


if __name__ == "__main__":
    main()
