"""Offline RPC regression for the final word, including a VAD pause before End."""
import json
import random
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bench = runpy.run_path(str(root / "tools/compare-provider.py"))
pcm = bench["read_wav"](root / "tests/fixtures/daylight-stars.wav", 1)
expected = "почему днем не видно звезд".split()
with bench["tools"].RPC(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()) as rpc:
    for session, pause in enumerate((512, 768, 320, 1600), 1):
        rpc.call("configure", dict(vad_pause_ms=pause))
        text, _ = bench["stream_result"](rpc, session, pcm, "ru", [1, 319, 511, 640, 1600], .15)
        assert bench["words"](text, "ru") == expected, (pause, text)
        # Shorten the trailing silence by 330 ms. A partial encoder step
        # must not lose the last consonant of the same utterance.
        short = rpc.call("stt.transcribe", bench["wav_params"](pcm[:-330*32], "ru"))
        assert bench["words"](short["text"], "ru") == expected, (pause, short)
        wav = rpc.call("stt.transcribe", bench["wav_params"](pcm, "ru"))
        assert bench["words"](wav["text"], "ru") == expected, (pause, wav)
    rng = random.Random(384)
    noise = b"".join(rng.randint(-20, 20).to_bytes(2, "little", signed=True) for _ in range(16000))
    for profile in ("fast", "balanced", "accurate"):
        rpc.call("configure", dict(quality=profile, dictionary="Ярославль, Циолковский",
                                   quiet_speech=True, normalize_units=True))
        for signal in (bytes(32000), noise):
            session += 1
            text, _ = bench["stream_result"](rpc, session, signal, "ru", [640], .2)
            assert not text, (profile, text)
        session += 1
        text, _ = bench["stream_result"](rpc, session, pcm, "ru", [640], .2)
        assert bench["words"](text, "ru") == expected, (profile, text)
        info = rpc.call("panel.action", {"action": "weights-status"})
        assert info["last_stream"]["session"] == session
        assert "Ярославль" not in str(info) and text not in str(info)
    if len(sys.argv) > 3:
        corpus = Path(sys.argv[3])
        refs = json.loads((corpus / "references.json").read_text(encoding="utf-8-sig"))
        for pause in (512, 768):
            rpc.call("configure", dict(vad_pause_ms=pause))
            for idx in (2, 3):
                item = refs[idx]
                audio = bench["read_wav"](corpus / item["wav"], 1)
                session += 1
                text, _ = bench["stream_result"](rpc, session, audio, "ru", [320, 561, 1600], .2)
                assert bench["words"](text, "ru") == bench["words"](item["reference"], "ru"), text
        rpc.call("configure", dict(quality="accurate", normalize_units=True))
        session += 1
        audio = bench["read_wav"](corpus / refs[9]["wav"], 1)
        text, _ = bench["stream_result"](rpc, session, audio, "ru", [640], .2)
        assert "15 мин " in text, text
    assert not rpc.network_calls
assert all(not {"text", "pcm", "audio", "dictionary"}.intersection(e) for e in rpc.diagnostics)
print("Final words, profile changes, privacy, silence and noise passed.")
