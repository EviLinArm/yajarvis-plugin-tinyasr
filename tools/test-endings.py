"""Offline RPC regression for the final word, including a VAD pause before End."""
import json
import random
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bench = runpy.run_path(str(root / "tools/compare-provider.py"))
pcm = bench["read_pcm"](root / "tests/fixtures/daylight-stars.pcm", 1)
expected = "почему днем не видно звезд".split()
with bench["tools"].RPC(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()) as rpc:
    session = 0
    for pause in (512, 768, 320, 1600):
        rpc.call("configure", dict(vad_pause_ms=pause))
        # Keep the last consonant even if End lands mid-step.
        for audio in (pcm, pcm[:-330*32]):
            session += 1
            text, _ = bench["stream_result"](rpc, session, audio, "ru", [1, 319, 511, 640, 1600], .2)
            assert bench["words"](text, "ru") == expected, (pause, text)
    # The last digit may arrive several encoder steps after the first one.
    # Replay the same PCM at normal cadence and as a burst of full frames.
    rpc.call("configure", dict(quality="fast", threads=4, vad_pause_ms=768))
    for name, number in [("fifteen", "15"), ("fifty", "50"), ("fifteen-thousand", "15000")]:
        audio = bench["read_pcm"](root / f"tests/fixtures/{name}.pcm", 1)
        for block, pace in [(640, 1), (1600, 0)]:
            session += 1
            text, _ = bench["stream_result"](rpc, session, audio, "ru", [block], pace)
            assert text.split()[-1:] == [number], (name, block, text)
            last = rpc.call("panel.action", {"action": "weights-status"})["last_stream"]
            assert last["session"] == session and last["samples"] == len(audio) // 2
            assert last["queue_wait_us"] >= 0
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
        assert 0 <= info["last_stream"]["before_flush_us"] <= info["last_stream"]["end_us"]
        assert "Ярославль" not in str(info) and text not in str(info)
    if len(sys.argv) > 3:
        corpus = Path(sys.argv[3])
        refs = json.loads((corpus / "references.json").read_text(encoding="utf-8-sig"))
        for pause in (512, 768):
            rpc.call("configure", dict(vad_pause_ms=pause))
            for idx in (2, 3):
                item = refs[idx]
                audio = bench["read_pcm"](corpus / item["pcm"], 1)
                session += 1
                text, _ = bench["stream_result"](rpc, session, audio, "ru", [320, 561, 1600], .2)
                assert bench["words"](text, "ru") == bench["words"](item["reference"], "ru"), text
        rpc.call("configure", dict(quality="accurate", normalize_units=True))
        session += 1
        audio = bench["read_pcm"](corpus / refs[9]["pcm"], 1)
        text, _ = bench["stream_result"](rpc, session, audio, "ru", [640], .2)
        assert "15 мин " in text, text
    assert not rpc.network_calls
assert all(not {"text", "pcm", "audio", "dictionary"}.intersection(e) for e in rpc.diagnostics)
print("Final words, numbers, PCM bursts, profile changes, privacy, silence and noise passed.")
