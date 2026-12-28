"""Import only the Streaming STT SDK at a pinned public YaJarvis commit."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SDK = ("jarvis", "plugin-sdk")
COMMIT = re.compile(r"[0-9a-f]{40}")
GITHUB = re.compile(r"https://github\.com/[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
WORKSPACE = """[workspace]
members = ["plugin-sdk"]
[workspace.package]
edition = "2024"
license = "MIT"
[workspace.dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = { version = "1", features = ["preserve_order"] }
tokio = { version = "1", default-features = false, features = ["rt", "net", "time", "sync", "macros", "io-util", "fs", "process", "signal"] }
"""


def fetch_sdk(repository, commit, work):
    if not GITHUB.fullmatch(repository) or not COMMIT.fullmatch(commit):
        raise SystemExit("sdk-pin.json needs a public HTTPS GitHub repository and a full commit SHA.")
    bare = work / "core.git"
    environment = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1",
                       GIT_CONFIG_GLOBAL=os.devnull)
    environment.pop("GIT_ASKPASS", None)
    subprocess.run(["git", "init", "--bare", "--quiet", str(bare)], env=environment, check=True)
    git = ["git", "-C", str(bare), "-c", "credential.helper="]
    subprocess.run([*git, "fetch", "--depth=1", "--no-tags", repository, commit],
                   env=environment, check=True)
    fetched = subprocess.check_output([*git, "rev-parse", "FETCH_HEAD"], text=True, env=environment).strip()
    if fetched != commit:
        raise SystemExit("Fetched SDK commit differs from sdk-pin.json.")
    archive = work / "sdk.zip"
    subprocess.run([*git, "archive", "--format=zip", f"--output={archive}",
                    fetched, "jarvis/plugin-sdk", "LICENSE"], env=environment, check=True)
    return archive


def extract_sdk(archive, destination, commit):
    with ZipFile(archive) as source:
        if commit and source.comment.decode("ascii") != commit:
            raise SystemExit("SDK archive is not an export of the pinned commit.")
        paths = set()
        for item in source.infolist():
            if item.is_dir():
                continue
            name = PurePosixPath(item.filename)
            if (name.is_absolute() or ".." in name.parts or "\\" in item.filename
                    or ":" in item.filename or stat.S_ISLNK(item.external_attr >> 16)
                    or (name.parts[:2] != SDK and name.as_posix() != "LICENSE") or name in paths):
                raise SystemExit("Unexpected member in the SDK archive.")
            paths.add(name)
            output = destination.joinpath(*name.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(source.read(item))

    required = ["LICENSE", "jarvis/plugin-sdk/Cargo.toml", "jarvis/plugin-sdk/src/streaming_stt.rs"]
    if any(not (destination / name).is_file() for name in required):
        raise SystemExit("The archive does not contain the Streaming STT SDK and its license.")
    (destination / "jarvis/Cargo.toml").write_text(WORKSPACE, encoding="utf-8")


def replace_sdk(staged, work):
    current = ROOT / ".sdk"
    if current.is_symlink() or (current.exists() and (not current.is_dir() or current.resolve() != current)):
        raise SystemExit("Expected .sdk to be a local generated directory.")
    previous = work / "previous-sdk"
    if current.exists():
        current.rename(previous)
    try:
        staged.rename(current)
    except OSError:
        if previous.exists():
            previous.rename(current)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if bool(args.archive) != bool(args.sha256):
        parser.error("--archive and --sha256 are required together")
    pin = json.loads((ROOT / "sdk-pin.json").read_text(encoding="utf-8"))
    if pin.get("contract") != 1:
        raise SystemExit("Streaming STT contract v1 is required.")
    commit = pin.get("commit", "")
    if commit and not COMMIT.fullmatch(commit):
        raise SystemExit("sdk-pin.json needs a full commit SHA.")
    with tempfile.TemporaryDirectory(prefix=".sdk-tmp-", dir=ROOT) as temp:
        work = Path(temp)
        if args.archive:
            archive = args.archive.resolve()
            if hashlib.sha256(archive.read_bytes()).hexdigest() != args.sha256.lower():
                raise SystemExit("SDK archive SHA-256 mismatch.")
        else:
            archive = fetch_sdk(pin.get("repository", ""), commit, work)
        staged = work / "sdk"
        extract_sdk(archive, staged, commit)
        replace_sdk(staged, work)
    print("Prepared the SDK for Classic Streaming STT v1.")


if __name__ == "__main__":
    main()
