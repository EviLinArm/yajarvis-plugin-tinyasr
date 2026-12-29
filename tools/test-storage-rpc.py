"""Offline Linux tests with real weights, the RPC process and the PC installer."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from unittest.mock import patch


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RPC = load("test-provider").RPC
installer = load("install-models")
MANIFEST = json.loads((installer.ROOT/"model-manifest.json").read_text())
REV = MANIFEST["revision"]


class Stand:
    """No adb invocation. Run only BusyBox operations under a temporary root."""
    def shell(self, command):
        result = subprocess.run(["/bin/sh", "-c", command], text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError("Shell refused the operation")
        return result.stdout.strip()

    @contextmanager
    def lock(self):
        yield

    def push(self, local, remote):
        with local.open("rb") as src:
            subprocess.run(["/bin/sh", "-c", installer.transfer_command(remote, local.stat().st_size)],
                           stdin=src, capture_output=True, check=True, timeout=90)


def migration_on_small_volume(binary, weights, volume):
    # A dedicated tmpfs makes free-space measurements independent of other tests.
    with tempfile.TemporaryDirectory(dir=volume) as tmp:
        parent = Path(tmp)
        data = parent/"jarvisd/plugins/tinyasr-classic/data"
        store = data/"models.tmp"
        data.mkdir(parents=True)
        files = [a["file"] for a in MANIFEST["assets"]]
        size = sum(a["bytes"] for a in MANIFEST["assets"])
        for name in files:
            shutil.copyfile(weights/name, data/name)
        before = shutil.disk_usage(parent).free
        assert 8 << 20 <= before < size, "Use an empty dedicated 47 MiB tmpfs"
        with RPC(binary, data, {"storage": "custom"}) as rpc:
            assert not store.exists()
            rpc.call("uninstall")
        assert all((data/n).is_file() and not (data/n).is_symlink() for n in files)
        with RPC(binary, data, {"storage": "data"}) as rpc:
            assert all((data/n).is_symlink() for n in files)
            assert not rpc.network_calls
            migrated = shutil.disk_usage(parent).free
            assert migrated >= 8 << 20
            rpc.call("uninstall")
        assert not store.exists() and data.exists()
        after = shutil.disk_usage(parent).free
        assert after - migrated >= size
        print(json.dumps({"free_before": before, "free_migrated": migrated, "free_removed": after}))


def migrate_external(binary, weights):
    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp)
        data = parent/"jarvisd/plugins/tinyasr-classic/data"
        old = parent/"tinyasr-classic/models"/("tinyasr-v2-"+REV)
        store = data/"models.tmp"
        pair = store/old.name
        old.mkdir(parents=True)
        legacy = data/("tinyasr-"+REV)
        legacy.mkdir(parents=True)
        names = [a["file"] for a in MANIFEST["assets"]]
        marker = "tinyasr-classic/weights/"+REV
        for name in names:
            shutil.copyfile(weights/name, old/name)
            (legacy/name).symlink_to(old/name)
            (data/name).symlink_to(old/name)
        (old/".owner").write_text("foreign")
        (old/"keep.txt").write_bytes(b"private")
        with RPC(binary, data) as rpc:
            assert not store.exists() and rpc.network_calls == 0
        (old/".owner").write_text(marker)
        # An unexpected symlink must not redirect publication or destroy the source.
        conflicting = parent/"other"
        conflicting.mkdir()
        store.symlink_to(conflicting, target_is_directory=True)
        with RPC(binary, data) as rpc:
            assert not list(conflicting.iterdir())
            assert all((old/n).is_file() for n in names)
        store.unlink()
        # Simulate a crash after both hard links, before switching all old names.
        pair.mkdir(parents=True)
        (pair/".owner").write_text(marker)
        for name in names:
            os.link(old/name, pair/name)
        (data/names[0]).unlink()
        (data/names[0]).symlink_to(pair/names[0])
        with RPC(binary, data) as rpc:
            assert rpc.network_calls == 0
            for name in names:
                assert not (old/name).exists() and (pair/name).stat().st_nlink == 1
                assert (data/name).samefile(pair/name) and (legacy/name).samefile(pair/name)
            assert (old/"keep.txt").read_bytes() == b"private"
        # Power loss between unlinking the two external names.
        (old/".owner").write_text(marker)
        os.link(pair/names[1], old/names[1])
        with RPC(binary, data) as rpc:
            assert not (old/names[1]).exists() and (pair/names[1]).stat().st_nlink == 1
            assert (old/"keep.txt").read_bytes() == b"private"
            rpc.call("uninstall")
        assert not store.exists() and (old/"keep.txt").read_bytes() == b"private"
        print("External ownership, symlinks and interrupted retirement OK", flush=True)


def test(binary, weights):
    files = {a["file"]: weights/a["file"] for a in MANIFEST["assets"]}
    for a in MANIFEST["assets"]:
        assert hashlib.sha256(files[a["file"]].read_bytes()).hexdigest() == a["sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp)
        data = parent/"jarvisd/plugins/tinyasr-classic/data"
        store = data/"models.tmp"
        pair = store/("tinyasr-v2-"+REV)
        data.mkdir(parents=True)
        (data.parent/"plugin.json").write_text("{}")
        for prefix in ("tinyasr-", "tinyasr-v2-"):
            old = data/(prefix+REV)
            old.mkdir()
            for name, src in files.items():
                shutil.copyfile(src, old/name)
            if prefix == "tinyasr-":
                stage = store/(".migrate-"+REV)
                stage.mkdir(parents=True)
                (stage/".owner").write_text("tinyasr-classic/weights/"+REV)
                os.link(old/"en-ru-uk.tzf", stage/"en-ru-uk.tzf")
            with RPC(binary, data) as rpc:
                assert all((old/n).is_symlink() and (old/n).samefile(pair/n) for n in files)
                assert rpc.network_calls == 0
            with RPC(binary, data) as rpc:
                assert rpc.network_calls == 0
                pending = [".tinyasr-install.Abcd1234", ".tinyasr-v2-123-456", ".migrate-"+REV]
                for name in pending:
                    stage = store/name
                    stage.mkdir()
                    (stage/".owner").write_text("tinyasr-classic/weights/"+REV)
                    (stage/"en-ru-uk.tzf").write_bytes(b"partial")
                rpc.call("uninstall")
            assert not store.exists() and data.exists()
            for n in files:
                (old/n).unlink()
                (data/n).unlink()
            old.rmdir()
            print("Migrated and removed", prefix, flush=True)

        previous = parent/"tinyasr-classic/models"
        with (patch.object(installer, "DATA", str(data)),
              patch.object(installer, "STORE", str(store)),
              patch.object(installer, "PREVIOUS_STORE", str(previous))):
            installer.install(Stand(), MANIFEST, files, "auto")
            assert pair.is_dir()
            with RPC(binary, data, {"vpn_only": True}) as rpc:
                rpc.call("panel.action", {"action": "install-weights"})
                rpc.wait_for_status(lambda s: "уже активны" in s["message"])
                assert rpc.network_calls == 0
                assert json.loads((data/"model-info.json").read_text())["revision"] == REV
            with RPC(binary, data) as rpc, (data/".tinyasr-v2.lock").open("ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                rpc.call("uninstall", error="хранилище")
                assert all((pair/n).is_file() for n in files)
            hidden = parent/"away"
            store.rename(hidden)
            store.symlink_to(hidden, target_is_directory=True)
            with RPC(binary, data, await_ready=False) as rpc:
                rpc.call("uninstall", error="хранилище")
            store.unlink()
            hidden.rename(store)
            assert (pair/".owner").exists()
            with RPC(binary, data) as rpc:
                marker = pair/".owner"
                actual = marker.read_text()
                marker.write_text("foreign")
                rpc.call("uninstall", error="хранилище")
                assert all((pair/n).is_file() for n in files)
                marker.write_text(actual)
            with RPC(binary, data) as rpc:
                vad = pair/"silero_vad.onnx"
                vad.rename(parent/"original")
                vad.symlink_to(parent/"original")
                rpc.call("uninstall", error="хранилище")
                assert (pair/"en-ru-uk.tzf").is_file() and vad.is_symlink()
                vad.unlink()
                (parent/"original").rename(vad)
            with RPC(binary, data) as rpc:
                (pair/"silero_vad.onnx").write_bytes(b"invalid")
                rpc.call("uninstall", error="хранилище")
                assert (pair/"en-ru-uk.tzf").exists()
            shutil.copyfile(files["silero_vad.onnx"], pair/"silero_vad.onnx")
            # Corrupt external weights must not hide a valid older installation.
            nested = data/("tinyasr-"+REV)
            nested.mkdir()
            for name, src in files.items():
                shutil.copyfile(src, nested/name)
            (pair/"en-ru-uk.tzf").write_bytes(b"invalid")
            with RPC(binary, data) as rpc:
                assert rpc.network_calls == 0
                assert (nested/"en-ru-uk.tzf").is_file()
            shutil.copyfile(files["en-ru-uk.tzf"], pair/"en-ru-uk.tzf")
            previous.parent.mkdir()
            store.rename(previous)
            data.parent.rename(parent/"removed")
            installer.orphan(Stand(), MANIFEST, False)
            installer.orphan(Stand(), MANIFEST, True)
            assert not previous.parent.exists()
            print("PC to panel, verified cleanup, conflicts, orphan fallback OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--small-volume", type=Path, help="Dedicated 47 MiB tmpfs")
    args = parser.parse_args()
    if args.small_volume:
        migration_on_small_volume(args.binary.resolve(), args.weights.resolve(), args.small_volume)
    migrate_external(args.binary.resolve(), args.weights.resolve())
    test(args.binary.resolve(), args.weights.resolve())
