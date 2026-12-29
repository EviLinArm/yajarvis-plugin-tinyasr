"""Install a verified, revision-pinned TinyASR model pair using an existing ADB connection."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
import re
import shlex
import subprocess
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
DATA = "/data/opt/jarvisd/plugins/tinyasr-classic/data"
STORE = DATA + "/models.tmp"
PREVIOUS_STORE = "/data/opt/tinyasr-classic/models"
DISK_RESERVE = 8 * 1024 * 1024
# A tmpfs copy occupies RAM alongside model initialization and the host.
RAM_RESERVE = 128 * 1024 * 1024


class Adb:
    def __init__(self, binary, serial):
        self.binary = binary
        self.holder = None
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
        self.check_lock()
        result = self.run(*self.prefix, "shell", "(" + source + "); printf '\n__RC__%s\n' $?", timeout=timeout)
        text, sep, status = result.rpartition("__RC__")
        if not sep or status != "0":
            raise RuntimeError("A device-side check or file operation failed.")
        return text.strip()

    def check_lock(self):
        if self.holder is not None and self.holder.poll() is not None:
            raise RuntimeError("Lost the installer lock. Check ADB and retry.")

    @contextmanager
    def lock(self):
        # Keep the device's flock alive across ADB transfers. EOF releases it
        # even if the PC process disappears. The panel locks the same inode.
        path = DATA + "/.tinyasr-v2.lock"
        command = (f"umask 077; test ! -L {path} || exit 1; exec 9>>{path}; "
                   "flock -n 9 || exit 1; echo LOCKED; read -r done")
        with subprocess.Popen([self.binary, *self.prefix, "shell", "-T", command],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            ready = Queue()
            Thread(target=lambda: ready.put(proc.stdout.readline()), daemon=True).start()
            try:
                try:
                    require(ready.get(timeout=10).strip() == b"LOCKED",
                            "Installer busy or device lock unavailable. Retry later.")
                except Empty as error:
                    raise RuntimeError("Timed out waiting for the installer lock.") from error
                self.holder = proc
                yield
            finally:
                self.holder = None
                proc.stdin.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def push(self, local, remote):
        self.check_lock()
        # A single binary shell stream avoids a second full copy on the device.
        # Recheck the reserve between blocks in case another plugin writes to flash.
        command = transfer_command(remote, local.stat().st_size)
        with local.open("rb") as source:
            result = subprocess.run([self.binary, *self.prefix, "shell", "-T", command],
                                    stdin=source, capture_output=True, timeout=240)
        if b"NO_SPACE" in result.stdout:
            raise RuntimeError("Insufficient space during transfer. Another process may be writing.")
        require(result.returncode == 0 and result.stdout.strip() == b"OK",
                "Transfer interrupted. Check free space and ADB.")


def transfer_command(remote, size):
    parent = shlex.quote(remote.rsplit("/", 1)[0])
    return (
        f"set -e; umask 077; set -C; exec 3>{shlex.quote(remote)}; left={size}; "
        "while [ $left -gt 0 ]; do "
        f"free=$(df -Pk {parent} | awk 'NR==2 {{print $4}}'); "
        f"test \"$free\" -ge $(((left+{DISK_RESERVE}+1023)/1024)) || {{ echo NO_SPACE; exit 1; }}; "
        "n=1048576; if [ $left -lt $n ]; then n=$left; fi; "
        "head -c $n >&3; left=$((left-n)); done; echo OK"
    )


def check_space(adb, parent, remaining):
    free = int(adb.shell(f"df -Pk {parent} | awk 'NR==2 {{print $4}}'")) * 1024
    need = remaining + DISK_RESERVE
    require(free >= need, f"Insufficient space: {free} bytes available, {need} required "
            f"including 8 MiB reserve, {need - free} bytes short.")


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
    with adb.lock():
        install_locked(adb, revision, assets, files, storage == "temporary")


def recover_staging(adb, parent, revision):
    # Called under the same flock as publication. An ADB disconnect can
    # prevent the previous process from running its finally block.
    marker = ("tinyasr-classic/weights/" if parent == STORE else "tinyasr-classic/adb/") + revision
    suffix = "[a-zA-Z0-9]" * 8
    adb.shell(f"""
        for dir in {parent}/.tinyasr-install.{suffix}; do
            [ -d "$dir" ] && [ ! -L "$dir" ] || continue
            (
                cd "$dir" || exit 1
                [ -f .owner ] && [ ! -L .owner ] || exit 0
                [ "$(wc -c < .owner)" -eq {len(marker)} ] || exit 0
                [ "$(cat .owner)" = "{marker}" ] || exit 0
                for item in * .[!.]* ..?*; do
                    [ ! -L "$item" ] || exit 0
                    [ -e "$item" ] || continue
                    [ -f "$item" ] || exit 0
                    case "$item" in .owner|en-ru-uk.tzf|silero_vad.onnx) ;; *) exit 0 ;; esac
                done
                rm -f en-ru-uk.tzf silero_vad.onnx .owner || exit 1
                rmdir "$dir"
            ) || exit 1
        done
        true
    """.strip())
    return marker


def install_locked(adb, revision, assets, files, temporary):
    parent = "/tmp" if temporary else STORE
    final = f"{parent}/tinyasr-{revision}" if temporary else f"{STORE}/tinyasr-v2-{revision}"
    if not temporary and verified(adb, DATA, assets):
        print("Both original model files are already verified. No copy is needed.")
        return
    if temporary:
        require(adb.shell("awk '$2==\"/tmp\" && $3==\"tmpfs\" {print \"yes\"}' /proc/mounts") == "yes",
                "The station does not have a dedicated /tmp tmpfs.")
    if not temporary:
        base = STORE.rsplit("/", 1)[0]
        adb.shell(f"test ! -L {base} && test ! -L {STORE} && "
                  f"umask 077 && mkdir -p {STORE} && test -d {STORE}")
    occupied = False
    previous = f"{PREVIOUS_STORE}/tinyasr-v2-{revision}"
    folders = ((final, f"{parent}/tinyasr-v2-{revision}") if temporary else
               (final, f"{DATA}/tinyasr-{revision}", f"{DATA}/tinyasr-v2-{revision}", previous))
    for folder in folders:
        if adb.shell(f"test ! -e {folder} && test ! -L {folder} || echo present") == "":
            continue
        occupied |= folder == final
        if (adb.shell(f"test -d {folder} && test ! -L {folder} && echo yes") == "yes"
                and verified(adb, folder, assets)):
            if not temporary and folder in (final, previous):
                require(adb.shell(owner_check(folder, revision, assets)) == "VERIFIED",
                        "Weights are not managed by this installer.")
            print("The pinned revision is already verified. No copy is needed.")
            return
    require(not occupied,
            "The installed revision is damaged or is not a directory.")
    size = sum(asset["bytes"] for asset in assets)
    if temporary:
        memory = int(adb.shell("awk '/^MemAvailable:/ {print $2}' /proc/meminfo")) * 1024
        require(memory >= size + RAM_RESERVE, "Insufficient RAM for temporary weights. Use persistent storage.")
    marker = recover_staging(adb, parent, revision)
    check_space(adb, parent, size)
    staged = adb.shell(f'umask 077; dir=$(mktemp -d {parent}/.tinyasr-install.XXXXXXXX) && '
                       f'printf %s {marker} > "$dir/.owner" && echo "$dir"')
    require(re.fullmatch(re.escape(parent) + r"/\.tinyasr-install\.[a-zA-Z0-9]{8}", staged),
            "Unexpected staging directory.")
    try:
        for asset in assets:
            adb.push(files[asset["file"]], staged + "/" + asset["file"])
            size -= asset["bytes"]
            check_space(adb, parent, size)
        require(verified(adb, staged, assets), "Verification failed after transfer.")
        check_space(adb, parent, 0)
        # BusyBox 1.31 lacks mv -T. Both installers own the same exclusive
        # lock during the existence check and same-filesystem rename.
        try:
            adb.shell(f"test ! -e {final} && test ! -L {final} && mv -n {staged} {final}")
        except RuntimeError:
            require(adb.shell(f"test -d {final} && test ! -L {final} && echo yes") == "yes"
                    and verified(adb, final, assets), "Could not activate the model pair.")
        require(verified(adb, final, assets), "The activated pair failed verification.")
    finally:
        # Explicit names only. If ADB is gone, the interrupted stage is inert.
        try:
            safe_files = " ".join(shlex.quote(staged + "/" + asset["file"]) for asset in assets)
            adb.shell(f"if [ -d {staged} ] && [ ! -L {staged} ]; then rm -f {safe_files} {staged}/.owner; rmdir {staged}; fi")
        except (RuntimeError, subprocess.TimeoutExpired):
            print("Could not clean the unactivated staging directory. Active weights were not removed.")
    selected = "temporary" if temporary else "auto or data"
    print(f"Both files verified and installed. Select storage {selected} and apply weights in TinyASR.")


def owner_check(folder, revision, assets):
    marker = "tinyasr-classic/weights/" + revision
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "Invalid revision")
    require(sorted(a["file"] for a in assets) == ["en-ru-uk.tzf", "silero_vad.onnx"],
            "Unexpected filenames")
    checks = [f"test ! -L {folder}", f"cd {folder}", "test -f .owner", "test ! -L .owner",
              f'test "$(wc -c < .owner)" -eq {len(marker)}', f'test "$(cat .owner)" = {marker}']
    for asset in assets:
        name = asset["file"]
        digest = asset["sha256"]
        require(re.fullmatch("[0-9a-f]{64}", digest), "Invalid hash")
        checks.extend([f"test ! -L {name}", f"test -f {name}",
                       f'test "$(sha256sum {name} | cut -c 1-64)" = {digest}'])
    return " && ".join(checks + ["echo VERIFIED"])


def orphan(adb, manifest, remove):
    # Only historical versions kept files outside the package.
    revision = manifest["revision"]
    folder = f"{PREVIOUS_STORE}/tinyasr-v2-{revision}"
    plugin = DATA.rsplit("/", 1)[0]
    base = PREVIOUS_STORE.rsplit("/", 1)[0]
    absent = " && ".join(f"test ! -e {plugin}{s} && test ! -L {plugin}{s}"
                         for s in ("", ".tmp", ".old"))
    check = owner_check(folder, revision, manifest["assets"])
    command = f"{absent} && test ! -L {base} && test ! -L {PREVIOUS_STORE} && {check}"
    if remove:
        command += (f" && {absent} && rm en-ru-uk.tzf silero_vad.onnx .owner && "
                    f"cd / && (rmdir {folder} {PREVIOUS_STORE} {base} 2>/dev/null || true) && echo REMOVED")
    reply = adb.shell(command).split()
    require(reply == (["VERIFIED", "REMOVED"] if remove else ["VERIFIED"]),
            "No verified orphan or plugin still present.")
    print("Removed verified weights." if remove else "Found verified orphan weights.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adb", required=True)
    parser.add_argument("--serial")
    parser.add_argument("--storage", choices=("auto", "data", "temporary"), default="auto")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check-orphans", action="store_true")
    actions.add_argument("--remove-orphans", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--vad", type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "model-manifest.json").read_text(encoding="utf-8"))
    try:
        if args.check_orphans or args.remove_orphans:
            require(args.serial, "Explicit --serial required for orphan operations.")
            return orphan(Adb(args.adb, args.serial), manifest, args.remove_orphans)
        require(args.model and args.vad, "Specify --model and --vad.")
        install(Adb(args.adb, args.serial), manifest,
                {"en-ru-uk.tzf": args.model, "silero_vad.onnx": args.vad}, args.storage)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
