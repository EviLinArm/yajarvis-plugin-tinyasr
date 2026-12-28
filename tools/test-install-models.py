"""Exercise model publication and interruption without a connected station."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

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
        self.target = installer.DATA + "/tinyasr-" + "a" * 40
        self.removed = []
        self.transfers = 0

    def shell(self, source):
        if source == "uname -m":
            return "aarch64"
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
        if source.startswith("umask"):
            self.staged = installer.DATA + "/.tinyasr-install.A1234567"
            return self.staged
        if "mv -T " in source:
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
            return "yes" if any(key.startswith(self.target) for key in self.files) else ""
        if source.startswith("test ! -e"):
            return "present" if any(key.startswith(self.target) for key in self.files) else ""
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


if __name__ == "__main__":
    unittest.main()
