"""Exercise model publication and interruption without a connected station."""
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("installer", Path(__file__).with_name("install-models.py"))
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)


class Transport:
    def __init__(self, assets, interrupt=False, free=100_000, race=False):
        self.files = {}
        self.staged = None
        self.assets = assets
        self.interrupt = interrupt
        self.free = free
        self.race = race
        self.target = installer.STORE + "/tinyasr-v2-" + "a" * 40
        self.removed = []
        self.transfers = 0

    @contextmanager
    def lock(self):
        self.locked = True
        try:
            yield
        finally:
            self.locked = False

    def shell(self, source):
        if source == "uname -m":
            return "aarch64"
        if "mkdir -p" in source:
            return ""
        if "echo VERIFIED" in source:
            return "VERIFIED"
        if source.startswith("test -f") and "/../plugin.json" in source:
            return "yes"
        if source.startswith("df -Pk"):
            return str(self.free)
        if source.startswith("awk") and "/proc/mounts" in source:
            return ""
        if source.startswith("if [ -f "):
            key = source.split()[3]
            data = self.files.get(key)
            return f"{len(data)}\n{hashlib.sha256(data).hexdigest()} {key}" if data else ""
        if source.startswith("for dir in "):
            assert self.locked
            return ""
        if source.startswith("umask"):
            self.staged = installer.STORE + "/.tinyasr-install.A1234567"
            return self.staged
        if "mv -T " in source:
            raise RuntimeError("BusyBox does not support mv -T")
        if "mv -n " in source:
            assert self.locked
            self.files.update({name.replace(self.staged,self.target): data for name,data in self.files.items()
                               if name.startswith(self.staged)})
            if self.race:
                raise RuntimeError("competing rename")
            return ""
        if source.startswith("if [ -d"):
            self.removed.extend(name for name in self.files if name.startswith(self.staged))
            for name in self.removed:
                self.files.pop(name, None)
            return ""
        if source.startswith("test -d"):
            return "yes" if any(key.startswith(source.split()[2]+"/") for key in self.files) else ""
        if source.startswith("test ! -e"):
            return "present" if any(key.startswith(source.split()[3]+"/") for key in self.files) else ""
        raise AssertionError(source)

    def push(self, local, remote):
        self.transfers += 1
        if self.interrupt and self.transfers == 2:
            raise RuntimeError("interrupted")
        self.files[remote] = local.read_bytes()


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="TinyASR модель ")
        self.addCleanup(temp.cleanup)
        self.paths = {}
        rows = []
        for name, content in {"en-ru-uk.tzf":b"model","silero_vad.onnx":b"vad"}.items():
            path = Path(temp.name)/name
            path.write_bytes(content)
            self.paths[name] = path
            rows.append(dict(file=name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
        self.manifest = dict(revision="a"*40, assets=rows)

    def test_existing_panel_cache_avoids_copy_even_when_full(self):
        adb = Transport(self.manifest["assets"], free=1)
        folder = installer.DATA + "/tinyasr-v2-" + self.manifest["revision"]
        adb.files = {folder+"/"+name: path.read_bytes() for name, path in self.paths.items()}
        installer.install(adb, self.manifest, self.paths, "auto")
        self.assertEqual(adb.transfers, 0)

    @unittest.skipUnless(Path("/bin/sh").exists(), "needs a POSIX shell")
    def test_binary_shell_transfer_preserves_block_boundaries(self):
        output = self.paths["silero_vad.onnx"].with_name("transfer test")
        payload = bytes(range(256)) * 8192 + b"tail"
        command = installer.transfer_command(str(output), len(payload))
        subprocess.run(["/bin/sh", "-c", command], input=payload, check=True, capture_output=True)
        self.assertEqual(output.read_bytes(), payload)
        self.assertNotEqual(subprocess.run(["/bin/sh", "-c", command], input=b"", capture_output=True).returncode, 0)
        self.assertEqual(output.read_bytes(), payload)

    @unittest.skipUnless(Path("/bin/sh").exists(), "needs a POSIX shell")
    def test_interrupted_stage_requires_ownership_and_only_known_files(self):
        class Local:
            def shell(self, source):
                subprocess.run(["/bin/sh", "-c", source], check=True)

        with tempfile.TemporaryDirectory() as root:
            revision = self.manifest["revision"]
            marker = installer.recover_staging(Local(), root, revision)
            stages = [Path(root)/f".tinyasr-install.{n:08}" for n in range(4)]
            for directory in stages:
                directory.mkdir()
                (directory/".owner").write_text(marker)
                (directory/"en-ru-uk.tzf").write_bytes(b"partial")
            (stages[1]/".owner").write_text("other")
            (stages[2]/"private").touch()
            (stages[3]/"silero_vad.onnx").symlink_to(stages[2]/"private")
            installer.recover_staging(Local(), root, revision)
            self.assertFalse(stages[0].exists())
            for directory in stages[1:]:
                self.assertEqual((directory/"en-ru-uk.tzf").read_bytes(), b"partial")
            self.assertTrue((stages[2]/"private").exists())

    def test_reserve_is_checked_before_and_during_copy(self):
        adb = Transport(self.manifest["assets"], free=8192)
        with self.assertRaisesRegex(RuntimeError, "short"):
            installer.install(adb, self.manifest, self.paths, "auto")
        self.assertEqual(adb.transfers, 0)
        adb.free = 20000
        push = adb.push

        def other_writer(local, remote):
            push(local, remote)
            adb.free = 1024

        adb.push = other_writer
        with self.assertRaisesRegex(RuntimeError, "short"):
            installer.install(adb, self.manifest, self.paths, "auto")
        self.assertEqual(adb.transfers, 1)
        self.assertFalse(adb.files)

    def test_pair_becomes_visible_and_repeated_install_reuses_it(self):
        adb = Transport(self.manifest["assets"], race=True)
        for _ in range(2):
            installer.install(adb,self.manifest,self.paths,"auto")
        self.assertEqual(adb.transfers,2)
        self.assertEqual(len(adb.removed),2)
        self.assertTrue(all(key.startswith(adb.target+"/") for key in adb.files))

    def test_interrupt_preserves_custom_existing_data(self):
        adb = Transport(self.manifest["assets"], interrupt=True)
        original = installer.DATA+"/owner-model.tzf"
        adb.files[original]=b"private"
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            installer.install(adb,self.manifest,self.paths,"data")
        self.assertEqual(adb.files,{original:b"private"})

    def test_declines_when_space_or_tmpfs_is_unavailable(self):
        adb = Transport(self.manifest["assets"], free=2)
        with self.assertRaisesRegex(RuntimeError,"space"):
            installer.install(adb,self.manifest,self.paths,"auto")
        with self.assertRaisesRegex(RuntimeError,"tmpfs"):
            installer.install(adb,self.manifest,self.paths,"temporary")
        self.assertEqual(adb.transfers,0)


    @unittest.skipUnless(Path("/bin/sh").exists(), "needs a POSIX shell")
    def test_real_shell_publication_and_orphan_cleanup(self):
        class Local:
            transfers = 0

            @contextmanager
            def lock(self):
                yield

            def shell(self, source):
                if source == "uname -m":
                    return "aarch64"
                result = subprocess.run(["/bin/sh", "-c", source], capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError("device side refusal")
                return result.stdout.strip()

            def push(self, local, remote):
                self.transfers += 1
                subprocess.run(["/bin/sh", "-c", installer.transfer_command(remote, local.stat().st_size)],
                               input=local.read_bytes(), capture_output=True, check=True)

        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)/"jarvisd/plugins/tinyasr-classic/data"
            store = data/"models.tmp"
            previous = Path(temp)/"tinyasr-classic/models"
            data.mkdir(parents=True)
            (data.parent/"plugin.json").write_text("{}")
            shell = Local()
            with (patch.object(installer, "DATA", str(data)),
                  patch.object(installer, "STORE", str(store)),
                  patch.object(installer, "PREVIOUS_STORE", str(previous))):
                for storage in ("data", "auto"):
                    installer.install(shell, self.manifest, self.paths, storage)
                self.assertEqual(shell.transfers, 2)
                pair = store/("tinyasr-v2-" + self.manifest["revision"])
                for name, path in self.paths.items():
                    self.assertEqual((pair/name).read_bytes(), path.read_bytes())
                    self.assertFalse((data/name).exists())
                # Simulate an existing installation of the former external layout.
                previous.parent.mkdir()
                store.rename(previous)
                store = previous
                pair = previous/pair.name
                installer.install(shell, self.manifest, self.paths, "auto")
                self.assertEqual(shell.transfers, 2)
                with self.assertRaises(RuntimeError):
                    installer.orphan(shell, self.manifest, True)
                for suffix in (".tmp", ".old"):
                    pending = data.parent.with_suffix(suffix)
                    data.parent.rename(pending)
                    with self.assertRaises(RuntimeError):
                        installer.orphan(shell, self.manifest, True)
                    pending.rename(data.parent)
                data.parent.rename(Path(temp)/"uninstalled")
                marker = pair/".owner"
                original = marker.read_text()
                marker.write_text("foreign")
                with self.assertRaises(RuntimeError):
                    installer.orphan(shell, self.manifest, True)
                marker.write_text(original)
                vad = pair/"silero_vad.onnx"
                vad.rename(store/"keep")
                vad.symlink_to(store/"keep")
                with self.assertRaises(RuntimeError):
                    installer.orphan(shell, self.manifest, True)
                vad.unlink()
                vad.write_bytes(b"changed")
                with self.assertRaises(RuntimeError):
                    installer.orphan(shell, self.manifest, True)
                vad.write_bytes(b"vad")
                installer.orphan(shell, self.manifest, False)
                self.assertTrue((pair/"en-ru-uk.tzf").is_file())
                installer.orphan(shell, self.manifest, True)
                self.assertFalse(pair.exists())
                self.assertEqual((store/"keep").read_bytes(), b"vad")


if __name__ == "__main__":
    unittest.main()
