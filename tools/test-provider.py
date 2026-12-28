"""Black-box SDK check using only the versioned public messages."""
import argparse
import base64
import io
import json
from pathlib import Path
import queue
import struct
import subprocess
import tempfile
import threading
import wave

ROOT = Path(__file__).resolve().parents[1]


class RPC:
    def __init__(self, binary, assets):
        self.stderr = tempfile.TemporaryFile()
        self.proc = subprocess.Popen([str(binary), str(assets)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.stderr)
        self.replies = queue.Queue()
        self.id = 0
        self.reader = threading.Thread(target=self.receive, daemon=True)
        self.reader.start()

    def receive(self):
        try:
            while frame := self.proc.stdout.read(4):
                size = struct.unpack("<I", frame)[0]
                if not 0 < size <= 4 << 20:
                    raise ValueError("bad frame size")
                self.replies.put(json.loads(self.proc.stdout.read(size)))
        except (OSError, ValueError, struct.error) as error:
            self.replies.put(error)

    def __enter__(self):
        assert self.call("init", dict(api=2))["api"] == 2
        return self

    def call(self, method, params=None, error=None):
        self.id += 1
        payload = json.dumps(dict(id=self.id, method=method, params=params), separators=(",", ":")).encode()
        self.proc.stdin.write(struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()
        reply = self.replies.get(timeout=12)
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
    for offset in range(0, samples, block):
        count = min(block, samples - offset)
        audio = base64.b64encode(bytes(2 * count)).decode("ascii")
        reply = rpc.call("stt.stream.feed", dict(session=session, offset=offset, samples=count, pcm=audio))
        assert reply == dict(session=session, received=offset + count), reply


def silence_wav(samples):
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(2 * samples))
    return base64.b64encode(output.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    binary, assets = args.binary.resolve(), args.assets.resolve()
    manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
    model = next(field for field in manifest["settings"] if field["key"] == "stt_model")
    assert model["type"] == "select" and model["options"] == [model["default"]] == ["en-ru-uk"]
    samples = 16000
    with RPC(binary, assets) as rpc:
        assert rpc.call("stt.stream.open", offer(1, model["default"], 2)) == {"status": "unsupported"}
        rpc.call("stt.stream.open", offer(1, "gemini-3.5-transcribe"), error="unsupported_model")
        assert rpc.call("stt.stream.open", offer(1, "")) == dict(status="ready", session=1, version=1)
        rpc.call("stt.stream.feed", dict(session=1, offset=1, samples=1, pcm="AAA="),
                 error="unexpected_offset_or_session")
        rpc.call("stt.stream.feed", dict(session=1, offset=0, samples=1, pcm="AA=="), error="invalid_pcm")
        rpc.call("stt.stream.cancel", dict(session=1))
        rpc.call("stt.stream.cancel", dict(session=1))
        rpc.call("stt.stream.end", dict(session=1, samples=0), error="unknown_session")
        for session, block in enumerate((320, 640, 777, 1600), 2):
            rpc.call("stt.stream.open", offer(session, model["default"]))
            feed_silence(rpc, session, samples, block)
            end = dict(session=session, samples=samples)
            assert rpc.call("stt.stream.end", end) == dict(**end, text="")
            rpc.call("stt.stream.end", end, error="unknown_session")
        assert rpc.call("stt.transcribe", dict(rate=16000, format="wav", language="ru",
                        audio_b64=silence_wav(samples))) == {"text": ""}
    assert sum(item["event"] == "stt_ready" for item in rpc.diagnostics) == 1
    with tempfile.TemporaryDirectory() as missing, RPC(binary, missing) as unloaded:
        unloaded.call("stt.stream.open", offer(1, model["default"]), error="missing_weights")
    print("Passed: four PCM fragment sizes, WAV fallback, model selection, cancellation and missing weights.")


if __name__ == "__main__":
    main()
