"""Run only inside an isolated ARM64 container with an unmodified YaJarvis binary."""
import contextlib
import hashlib
import http.cookiejar
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

HOST = Path("/fixture/host")
PACKAGE = Path("/fixture/plugin.zip").read_bytes()
OLD = Path("/fixture/old.zip").read_bytes()
MANIFEST = json.loads(Path("/fixture/model-manifest.json").read_text())
ID = "tinyasr-classic"
ENDPOINT = "/api/plugins/" + ID
BASE = "http://127.0.0.1:18849"
CLIENT = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
START = time.monotonic()


def event(name, **details):
    print(json.dumps({"step": name, "seconds": round(time.monotonic()-START, 3), **details}), flush=True)


def api(path, method="GET", data=None):
    raw = isinstance(data, bytes)
    body = data if raw or data is None else json.dumps(data).encode()
    headers = {"X-Jarvis": "1", "Content-Type": "application/zip" if raw else "application/json"}
    with CLIENT.open(urllib.request.Request(BASE+path, body, headers, method=method), timeout=35) as r:
        return r.read() if path == "/api/backup" else json.load(r)


def wait(predicate, seconds=40):
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        try:
            result = predicate()
            if result:
                return result
        except OSError:
            pass
        time.sleep(.2)
    raise TimeoutError("Host did not reach expected state")


def upload(package):
    assert api("/api/plugins/upload", "POST", package)["ok"]


def enable(on):
    assert api(ENDPOINT+"/enable", "POST", {"on": on})["ok"]


def installed():
    return next(item for item in api("/api/plugins")["installed"] if item["id"] == ID)


def status():
    return api(ENDPOINT+"/actions/weights-status", "POST", {})["message"]


def ready(seconds=40):
    wait(lambda: "Активные веса" in status(), seconds)


def exercise(parent):
    data = parent/"jarvisd"
    data.mkdir()
    (data/"no-alice").touch()
    (data/"settings.json").write_text(json.dumps(dict(language="ru", memory={"off": True},
        maintenance=True, timezone="UTC", night={"enabled": True, "from": "00:00", "to": "23:59"},
        update_auto=False, update_check=False, standalone_no_alice=True, native_timers=False)))
    current = data/"jarvisd"
    shutil.copyfile(HOST, current)
    current.chmod(0o700)
    assets = data/"plugins"/ID/"data"
    models = assets/"models.tmp"
    previous = parent/ID/"models"
    pair = models/("tinyasr-v2-"+MANIFEST["revision"])
    with (data/"fixture.log").open("w+") as log:
        def start():
            return subprocess.Popen(
                [str(current), "-data", str(data), "-mic", str(parent/"mic.sock"),
                 "-listen", "127.0.0.1:18849"], env=dict(os.environ, JARVIS_NO_AUTOUPDATE="1"),
                stdout=log, stderr=log)

        def restart_offline():
            nonlocal proc
            proc.terminate()
            proc.wait(timeout=12)
            proc = start()
            assert wait(lambda: api("/healthz"))["version"] == os.environ["HOST_VER"]
            assert api("/api/login", "POST", {"password": "isolated-test-storage"})["ok"]
            # YaJarvis delays network-enabled plugins by up to 60 s on an offline boot.
            ready(95)
            assert "Потоки для следующей реплики — 1." in status(), status()

        proc = start()
        try:
            assert wait(lambda: api("/healthz"))["version"] == os.environ["HOST_VER"]
            assert api("/api/setup", "POST", {"password": "isolated-test-storage"})["ok"]
            upload(OLD)
            enable(False)
            assert api(ENDPOINT+"/settings", "POST", {"threads": 1, "vad_pause_ms": 640})["ok"]
            assets.mkdir(exist_ok=True)
            inodes = {}
            for asset in MANIFEST["assets"]:
                name = asset["file"]
                shutil.copyfile(Path("/weights")/name, assets/name)
                inodes[name] = (assets/name).stat().st_ino
            try:
                api("/api/backup")
                raise AssertionError("Legacy oversized file unexpectedly accepted")
            except urllib.error.HTTPError as e:
                assert "en-ru-uk.tzf" in e.read().decode()
            event("legacy backup rejected")
            if os.environ.get("TEST_EXTERNAL"):
                enable(True)
                ready()
                assert "отдельное хранилище" in status(), status()
                for name, inode in inodes.items():
                    assert (previous/pair.name/name).stat().st_ino == inode
                    assert (assets/name).is_symlink()
                event("previous release installed external weights")
            upload(PACKAGE)
            if not os.environ.get("TEST_EXTERNAL"):
                enable(True)
            ready()
            assert "data/models.tmp" in status(), status()
            assert not previous.exists()
            for name, inode in inodes.items():
                assert (pair/name).stat().st_ino == inode
                assert (pair/name).stat().st_nlink == 1
                assert (assets/name).is_symlink() and (assets/name).samefile(pair/name)
            event("zero-copy migration")
            # Prove the whole subtree is ignored, including unfinished files.
            (models/"incomplete.part").write_bytes(b"incomplete")
            archive = api("/api/backup")
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                assert z.testzip() is None
                assert not any("models.tmp/" in n or n.endswith((".onnx", ".tzf")) for n in z.namelist())
                assert f"data/plugins/{ID}/data/model-info.json" in z.namelist()
                assert json.loads(z.read("data/plugins.json"))[ID]["settings"]["threads"] == 1
            event("backup", bytes=len(archive))
            if os.environ.get("TEST_NIGHTLY"):
                def nightly():
                    return next((data/"backups").glob("nightly-*.zip"), None)
                event("waiting for maintenance")
                saved = wait(nightly, 655)
                archive = saved.read_bytes()
                with zipfile.ZipFile(io.BytesIO(archive)) as z:
                    assert z.testzip() is None
                    assert f"data/plugins/{ID}/data/model-info.json" in z.namelist()
                    assert not any("models.tmp/" in n or n.endswith((".onnx", ".tzf")) for n in z.namelist())
                event("nightly", bytes=len(archive))
            assert api(ENDPOINT+"/settings", "POST", {"threads": 2})["ok"]
            try:
                api("/api/backup/restore", "POST", archive[:-32])
                raise AssertionError("Truncated backup accepted")
            except urllib.error.HTTPError as e:
                assert e.code == 400
            assert json.loads((data/"plugins.json").read_text())[ID]["settings"]["threads"] == 2
            assert api("/api/backup/restore", "POST", archive)["ok"]
            assert json.loads((data/"plugins.json").read_text())[ID]["settings"]["threads"] == 1
            ready()
            event("restore with weights")
            restart_offline()
            assert all((pair/n).stat().st_ino == inode for n, inode in inodes.items())
            event("offline host restart with restored settings")
            enable(False)
            upload(OLD)
            enable(True)
            ready()
            enable(False)
            upload(PACKAGE)
            enable(True)
            ready()
            assert "data/models.tmp" in status()
            assert all((pair/n).stat().st_ino == inode for n, inode in inodes.items())
            assert not previous.exists()
            event("offline downgrade and upgrade")
            enable(False)
            upload(PACKAGE)
            assert all((pair/n).stat().st_ino == inode for n, inode in inodes.items())
            assert (models/"incomplete.part").read_bytes() == b"incomplete"
            current_state = installed()
            assert not current_state["enabled"] and not current_state["running"]
            event("disabled update preserved model directory")
            sentinel = parent/"keep.txt"
            sentinel.write_text("unrelated")
            (models/"foreign-link").symlink_to(sentinel)
            # Keep descriptors open to prove that no hard links survived deletion.
            with contextlib.ExitStack() as handles:
                files = [handles.enter_context((pair/n).open("rb")) for n in inodes]
                assert api(ENDPOINT, "DELETE")["ok"]
                assert not assets.parent.exists() and not previous.exists()
                assert all(os.fstat(f.fileno()).st_nlink == 0 for f in files)
            assert sentinel.read_text() == "unrelated"
            event("disabled uninstall removed both weights and staging")
            # Failed startup has no uninstall callback either. Break only this
            # disposable package, never the host or the read-only input archive.
            upload(PACKAGE)
            enable(False)
            for name in inodes:
                shutil.copyfile(Path("/weights")/name, assets/name)
            enable(True)
            ready()
            enable(False)
            (assets.parent/ID).rename(assets.parent/"disabled-binary")
            enable(True)
            failed = installed()
            assert failed["enabled"] and not failed["running"] and failed.get("error")
            assert pair.is_dir()
            assert api(ENDPOINT, "DELETE")["ok"]
            assert not assets.parent.exists() and not previous.exists()
            event("uninstall after failed startup removed weights")

            restore = api("/api/backup/restore", "POST", archive)
            # YaJarvis excludes plugins uploaded from a local ZIP (source "file").
            assert restore["ok"] and ID not in restore["pending_plugins"], restore
            assert not (assets.parent/"plugin.json").exists()
            assert json.loads((data/"plugins.json").read_text())[ID]["settings"]["threads"] == 1
            assert not pair.exists()
            assert not (assets/"en-ru-uk.tzf").exists()
            upload(PACKAGE)
            enable(True)
            wait(lambda: "Установите стандартные веса" in status())
            assert "Активные веса" not in status()
            assert api(ENDPOINT, "DELETE")["ok"]
            event("restore without weights and uninstall")
            # Restore the local ZIP, settings and a separately saved offline pair.
            upload(PACKAGE)
            assert api("/api/backup/restore", "POST", archive)["ok"]
            assert json.loads((data/"plugins.json").read_text())[ID]["settings"]["threads"] == 1
            # Without self-update the host retains its old settings in RAM until restart.
            # Do not toggle the plugin or edit settings before reloading plugins.json.
            for name in inodes:
                shutil.copyfile(Path("/weights")/name, assets/name)
            restart_offline()
            assert all((assets/n).is_symlink() for n in inodes)
            assert api(ENDPOINT, "DELETE")["ok"]
            assert not assets.parent.exists() and not previous.exists()
            assert sentinel.read_text() == "unrelated"
            event("running uninstall removed both weights")
            event("offline recovery from ZIP, backup and local pair", passed=True)
        except Exception:
            log.seek(0)
            print(log.read()[-2500:])
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    assert hashlib.sha256(HOST.read_bytes()).hexdigest() == os.environ["HOST_SHA"]
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))
