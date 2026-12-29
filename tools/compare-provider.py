"""Shared helpers for offline recognition tests with mono PCM16 LE at 16 kHz."""
import array
import base64
import importlib.util
import itertools
from pathlib import Path
import re
import sys
import time

SPEC = importlib.util.spec_from_file_location("provider_tests", Path(__file__).with_name("test-provider.py"))
tools = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tools)

NUMBERS = {
    "ru": {"7": "семь", "5": "пять", "15": "пятнадцать", "50": "пятьдесят", "+": "плюс"},
    "uk": {"7": "сім", "5": "пять", "15": "пятнадцять", "+": "плюс"},
    "en": {"7": "seven", "5": "five", "15": "fifteen", "+": "plus"},
}


def words(text, lang):
    normalized = text.casefold().replace("ё", "е")
    normalized = re.sub(r"(?<=\w)['’ʼ](?=\w)", "", normalized)
    tokens = re.findall(r"[^\W_]+|\+", normalized)
    vocab = NUMBERS[lang]
    return [vocab.get(token, token) for token in tokens]


def edits(expected, actual):
    row = list(range(len(actual) + 1))
    for i, expected_word in enumerate(expected, 1):
        previous, row = row, [i]
        for j, actual_word in enumerate(actual, 1):
            row.append(min(previous[j] + 1, row[-1] + 1,
                           previous[j - 1] + (expected_word != actual_word)))
    return row[-1]


def read_pcm(path, gain=1):
    data = path.read_bytes()
    if not data or len(data) % 2:
        raise ValueError(f"{path}: expected whole 16-bit PCM samples")
    if gain == 1:
        return data
    samples = array.array("h", data)
    if sys.byteorder != "little":
        samples.byteswap()
    scaled = array.array("h", (round(v * gain) for v in samples))
    if sys.byteorder != "little":
        scaled.byteswap()
    return scaled.tobytes()


def stream_result(rpc, session, pcm, lang, layout, pace):
    offer = dict(tools.offer(session, "en-ru-uk"), language=lang)
    assert rpc.call("stt.stream.open", offer)["status"] == "ready"
    offset = 0
    start = time.perf_counter()
    for size in itertools.cycle(layout):
        if offset == len(pcm):
            break
        wait = start + offset / 32000 * pace - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        data = pcm[offset:offset + 2 * size]
        result = rpc.call("stt.stream.feed", dict(session=session, offset=offset // 2,
                         samples=len(data) // 2, pcm=base64.b64encode(data).decode("ascii")))
        offset += len(data)
        assert result["received"] == offset // 2
    begin = time.perf_counter()
    final = rpc.call("stt.stream.end", dict(session=session, samples=len(pcm) // 2))
    assert final["session"] == session and final["samples"] == len(pcm) // 2
    return final["text"], (time.perf_counter() - begin) * 1000
