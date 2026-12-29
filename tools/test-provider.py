"""Black-box SDK check using only the versioned public messages."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave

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


def silence_wav(samples):
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(2 * samples))
    return base64.b64encode(output.getvalue()).decode("ascii")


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
            assert rpc.call("stt.transcribe", dict(rate=16000, format="wav",
                            audio_b64=silence_wav(16000))) == {"text": ""}

            rpc.call("configure", defaults)
            assert "Веса применены" in panel(rpc, "apply-weights")
            assert "768 мс" in panel(rpc, "weights-status")
            assert rpc.call("stt.transcribe", dict(rate=16000, format="wav",
                            audio_b64=silence_wav(16000))) == {"text": ""}
            assert rpc.proc.pid == pid and rpc.proc.poll() is None
        decodes = [(event["threads"], event["vad_pause_ms"]) for event in rpc.diagnostics
                   if event["event"] == "stt_done"]
        assert decodes == [(2, 768), (1, 640), (1, 640), (2, 768)], decodes

        with RPC(binary, data, {"threads": 3, "vad_pause_ms": 896}) as restarted:
            status = panel(restarted, "weights-status")
            assert "реплики — 3" in status and "896 мс" in status


def test_modes(binary, assets):
    wav = dict(rate=16000, format="wav", language="ru", audio_b64=silence_wav(2187))
    with RPC(binary, assets, {"mode": "wav"}) as rpc:
        assert rpc.call("stt.stream.open", offer(1, "")) == {"status": "unsupported"}
        rpc.call("stt.stream.feed", dict(session=1, offset=0, samples=1, pcm="AAA="), error="unknown_session")
        assert rpc.call("stt.transcribe", wav) == {"text": ""}
        assert "WAV Online" in panel(rpc, "weights-status")
        rpc.call("stt.transcribe", dict(wav, audio_b64="!!!!"), error="invalid_base64")
        rpc.call("stt.transcribe", dict(wav, audio_b64="AAAA"), error="RIFF/WAVE")
        rpc.call("stt.transcribe", dict(wav, audio_b64=silence_wav(736001)), error="wav_limit")
        rpc.call("stt.transcribe", dict(wav, rate=8000), error="expected_16khz_wav")
        assert "прошла" in panel(rpc, "self-test")
        for beam in (1, 2, 4):
            rpc.call("configure", {"mode": "wav", "language": "profile", "wav_decoder": "context", "wav_beam": beam})
            for locale in ("ru-RU", "ru_RU", " UK_ua ", "en-US", ""):
                assert rpc.call("stt.transcribe", dict(wav, language=locale)) == {"text": ""}
            rpc.call("stt.transcribe", dict(wav, language="de-DE"), error="unsupported_language")
            assert "WAV Context" in panel(rpc, "weights-status")
        rpc.call("configure", {"language": "uk"})
        assert rpc.call("stt.transcribe", dict(wav, language="en-US")) == {"text": ""}
        assert "язык uk" in panel(rpc, "weights-status")
        assert rpc.call("stt.stream.open", dict(offer(2, ""), language="en-US"))["status"] == "ready"
        rpc.call("configure", {"mode": "wav", "language": "en"})
        rpc.call("stt.stream.cancel", {"session": 1})
        feed_silence(rpc, 2, 913, 319)
        assert rpc.call("stt.stream.end", dict(session=2, samples=913))["text"] == ""
        assert "Streaming, язык uk" in panel(rpc, "weights-status")
        assert rpc.call("stt.stream.open", offer(3, "")) == {"status": "unsupported"}
        assert rpc.call("stt.transcribe", wav) == {"text": ""}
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
    legacy = dict(stt_model="en-ru-uk", threads=2, vad_pause_ms=768, asr_file="en-ru-uk.tzf",
                  asr_sha256="", vad_file="silero_vad.onnx", vad_sha256="")
    assert all(defaults[key] == value for key, value in legacy.items())
    assert defaults | legacy == dict(legacy, mode="auto", language="ru", storage="auto",
                                     wav_decoder="online", wav_beam="1", vpn_only=False,
                                     quality="fast", dictionary="", normalize_units=False,
                                     quiet_speech=False)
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
        for session, block in enumerate((1, 319, 320, 512, 640, 777, 1600), 2):
            rpc.call("stt.stream.open", offer(session, model["default"]))
            count = 701 if block == 1 else samples
            feed_silence(rpc, session, count, block)
            end = dict(session=session, samples=count)
            assert rpc.call("stt.stream.end", end) == dict(**end, text="")
            rpc.call("stt.stream.end", end, error="unknown_session")
        assert rpc.call("stt.transcribe", dict(rate=16000, format="wav", language="ru",
                        audio_b64=silence_wav(samples))) == {"text": ""}
    assert sum(item["event"] == "stt_ready" for item in rpc.diagnostics) == 1
    with tempfile.TemporaryDirectory() as missing, RPC(binary, missing, await_ready=False) as unloaded:
        unloaded.wait_for_status(lambda state: "missing_weights" in state["message"])
        unloaded.call("stt.stream.open", offer(1, model["default"]), error="missing_weights")
        for name in ("en-ru-uk.tzf", "silero_vad.onnx"):
            shutil.copyfile(assets / name, Path(missing) / name)
        assert "Веса применены" in panel(unloaded, "apply-weights")
        assert unloaded.call("stt.transcribe", dict(rate=16000, format="wav",
                              audio_b64=silence_wav(16000))) == {"text": ""}
    # Missing user files must not hide the working local fallback or prompt a download.
    with RPC(binary, assets, {"asr_file": "absent.tzf", "asr_sha256": "0" * 64}) as fallback:
        status = panel(fallback, "weights-status")
        assert "Активные веса — en-ru-uk.tzf" in status
        assert "не применены" in status and "missing_weights" not in status
        assert fallback.network_calls == 0
        fallback.call("configure", defaults)
        assert "не применены" not in panel(fallback, "weights-status")
    live_settings_test(binary, assets, legacy)
    test_modes(binary, assets)
    sample = ROOT / "tests/fixtures/daylight-stars.wav"
    packed = base64.b64encode(sample.read_bytes()).decode("ascii")
    request = dict(rate=16000, format="wav", audio_b64=packed)
    with RPC(binary, assets) as rpc:
        online = rpc.call("stt.transcribe", request)["text"]
        assert online.casefold().replace("ё", "е").startswith("почему днем не видно"), online
        rpc.call("configure", {"wav_decoder": "context", "wav_beam": 2})
        context = rpc.call("stt.transcribe", request)["text"]
        assert context.casefold().replace("ё", "е").rstrip(".?!") == "почему днем не видно звезд", context
    for event in rpc.diagnostics:
        assert all(key not in event for key in ("text", "audio", "audio_b64", "pcm")), event
    print("Passed: seven PCM fragment sizes, WAV fallback, model selection, cancellation and missing weights.")
    print("Passed: per-turn settings, idle weight reload, rejected files, rollback and defaults in the same process.")


if __name__ == "__main__":
    main()
