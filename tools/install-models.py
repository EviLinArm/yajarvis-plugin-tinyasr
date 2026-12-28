"""Install a verified, revision-pinned TinyASR model pair using an existing ADB connection."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = "/data/opt/jarvisd/plugins/tinyasr-classic/data"
DISK_RESERVE = 3 * 1024 * 1024
# A tmpfs copy occupies RAM alongside model initialization and the host.
RAM_RESERVE = 128 * 1024 * 1024


class Adb:
    def __init__(self, binary, serial):
        self.binary = binary
        lines = self.run("devices").splitlines()[1:]
        targets = [line.split()[:2] for line in lines if line.strip()]
        if serial is None:
            if len(targets) != 1:
                raise RuntimeError("Specify -Serial when there is more than one device, or none is visible.")
            serial = targets[0][0]
        if [serial, "device"] not in targets:
            raise RuntimeError("The selected ADB device is offline or unauthorized.")
        self.prefix = ("-s", serial)

    def run(self, *args, timeout=20):
        result = subprocess.run([self.binary, *args], capture_output=True, timeout=timeout)
        if result.returncode != 0:
            raise RuntimeError(f"ADB {args[2] if args[:1] == ('-s',) else args[0]} failed.")
        return result.stdout.decode("utf-8", errors="replace").strip()

    def shell(self, source, timeout=20):
        result = self.run(*self.prefix, "shell", "(" + source + "); printf '\n__RC__%s\n' $?", timeout=timeout)
        text, sep, status = result.rpartition("__RC__")
        if not sep or status != "0":
            raise RuntimeError("A device-side check or file operation failed.")
        return text.strip()

    def push(self, local, remote):
        self.run(*self.prefix, "push", str(local), remote, timeout=240)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def metadata(path):
    with path.open("rb") as source:
        return path.stat().st_size, hashlib.file_digest(source, "sha256").hexdigest()


def verified(adb, directory, entries):
    for asset in entries:
        path = shlex.quote(directory + "/" + asset["file"])
        value = adb.shell(f"if [ -f {path} ]; then wc -c < {path}; sha256sum {path}; fi")
        fields = value.split()
        if len(fields) < 2 or fields[:2] != [str(asset["bytes"]), asset["sha256"]]:
            return False
    return True


def install(adb, manifest, files, storage):
    assets = manifest["assets"]
    revision = manifest["revision"]
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "Invalid pinned revision.")
    require({asset["file"] for asset in assets} == set(files) and len(assets) == len(files),
            "Invalid standard model manifest.")
    for asset in assets:
        require(metadata(files[asset["file"]]) == (asset["bytes"], asset["sha256"]),
                f"Checksum or size differs for {asset['file']}.")
    require(adb.shell("uname -m") == "aarch64", "Select the ARM64 station with -Serial.")
    require(adb.shell(f"test -f {DATA}/../plugin.json && echo yes") == "yes",
            "Install TinyASR Classic through the YaJarvis panel first.")
    temporary = storage == "temporary"
    parent = "/tmp" if temporary else DATA
    final = f"{parent}/tinyasr-{revision}"
    if not temporary and verified(adb, DATA, assets):
        print("Both original model files are already verified. No copy is needed.")
        return
    if adb.shell(f"test ! -e {final} && test ! -L {final} || echo present") != "":
        require(adb.shell(f"test -d {final} && test ! -L {final} && echo yes") == "yes"
                and verified(adb, final, assets), "The installed revision is damaged or is not a directory.")
        print("The pinned revision is already verified. No copy is needed.")
        return
    size = sum(asset["bytes"] for asset in assets)
    if temporary:
        require(adb.shell("awk '$2==\"/tmp\" && $3==\"tmpfs\" {print \"yes\"}' /proc/mounts") == "yes",
                "The station does not have a dedicated /tmp tmpfs.")
        memory = int(adb.shell("awk '/^MemAvailable:/ {print $2}' /proc/meminfo")) * 1024
        require(memory >= size + RAM_RESERVE, "Insufficient RAM for temporary weights. Use persistent storage.")
    free = int(adb.shell(f"df -Pk {parent} | awk 'NR==2 {{print $4}}'")) * 1024
    require(free >= size + DISK_RESERVE, "Insufficient space for the new pair and the storage reserve.")
    staged = adb.shell(f"umask 077; mktemp -d {parent}/.tinyasr-install.XXXXXXXX")
    require(re.fullmatch(re.escape(parent) + r"/\.tinyasr-install\.[a-zA-Z0-9]{8}", staged),
            "Unexpected staging directory.")
    try:
        for asset in assets:
            adb.push(files[asset["file"]], staged + "/" + asset["file"])
        require(verified(adb, staged, assets), "Verification failed after transfer.")
        # A competing installer can publish only the same checked revision. The
        # previous revision and any manually supplied files are left in place.
        try:
            adb.shell(f"test ! -e {final} && test ! -L {final} && mv -T {staged} {final}")
        except RuntimeError:
            require(adb.shell(f"test -d {final} && test ! -L {final} && echo yes") == "yes"
                    and verified(adb, final, assets), "Could not activate the model pair.")
        require(verified(adb, final, assets), "The activated pair failed verification.")
    finally:
        # Explicit names only. If ADB is gone, the interrupted stage is inert.
        try:
            safe_files = " ".join(shlex.quote(staged + "/" + asset["file"]) for asset in assets)
            adb.shell(f"if [ -d {staged} ] && [ ! -L {staged} ]; then rm -f {safe_files}; rmdir {staged}; fi")
        except (RuntimeError, subprocess.TimeoutExpired):
            print("Could not clean the unactivated staging directory. Active weights were not removed.")
    selected = "temporary" if temporary else "auto or data"
    print(f"Both files verified and installed. Select storage {selected} and apply weights in TinyASR.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adb", required=True)
    parser.add_argument("--serial")
    parser.add_argument("--storage", choices=("auto", "data", "temporary"), default="auto")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vad", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "model-manifest.json").read_text(encoding="utf-8"))
    try:
        install(Adb(args.adb, args.serial), manifest,
                {"en-ru-uk.tzf": args.model, "silero_vad.onnx": args.vad}, args.storage)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
