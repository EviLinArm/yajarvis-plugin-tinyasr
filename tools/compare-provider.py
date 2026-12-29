"""Paired, local WAV/Streaming checks on synthetic or explicitly permitted speech."""
import argparse
import array
import base64
import ctypes
import importlib.util
import io
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import time
import wave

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


def read_wav(path, gain):
    with wave.open(str(path), "rb") as source:
        assert (source.getframerate(), source.getsampwidth(), source.getnchannels()) == (16000, 2, 1)
        data = source.readframes(source.getnframes())
    if gain == 1:
        return data
    values = array.array("h")
    values.frombytes(data)
    return array.array("h", (round(v * gain) for v in values)).tobytes()


def wav_params(pcm, lang):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", ""))
        writer.writeframes(pcm)
    return dict(rate=16000, format="wav", model="en-ru-uk", language=lang,
                audio_b64=base64.b64encode(stream.getvalue()).decode("ascii"))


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


def cpu_time(rpc):
    values = [ctypes.c_ulonglong() for _ in range(4)]
    handle = ctypes.c_void_p(int(rpc.proc._handle))
    ok = ctypes.windll.kernel32.GetProcessTimes(handle, *(ctypes.byref(item) for item in values))
    if not ok:
        raise ctypes.WinError()
    return (values[2].value + values[3].value) / 10000


def compare(args, corpus, rows):
    mode_settings = dict(language="profile")
    old = tools.RPC(args.baseline, args.assets, mode_settings if args.v2 else None,
                    await_ready=args.v2)
    new = tools.RPC(args.candidate, args.assets, mode_settings)
    baseline_label, candidate_label = ("0.5.0", "0.5.0-v2") if args.v2 else ("0.4.0", "0.5.0")
    if args.review:
        baseline_label, candidate_label = "before", "after"
    version = {baseline_label: old, candidate_label: new}
    full_modes = ("online", "context-1", "context-2", "context-4")
    with old, new:
        s = 0
        for iteration in range(args.repeat):
            for item in corpus:
                lang = item.get("lang", "ru")
                path = args.fixtures / item["wav"]
                labels = (baseline_label, candidate_label)
                if iteration % 2:
                    labels = labels[::-1]
                for level in (1, *args.quiet):
                    pcm = read_wav(path, level)
                    for label in labels:
                        if label == "0.4.0" and lang != "ru":
                            continue
                        rpc = version[label]
                        modes = ("online",) if label == "0.4.0" else full_modes
                        if not args.wav_only and level == 1:
                            modes = (*modes, "stream")
                        for mode in modes:
                            if args.stream_only and mode != "stream":
                                continue
                            s += 1
                            if label != "0.4.0" and mode != "stream":
                                decoder, _, beam = mode.partition("-")
                                rpc.call("configure", dict(mode_settings, wav_decoder=decoder, wav_beam=int(beam or "1")))
                            start, cpu = time.perf_counter(), cpu_time(rpc)
                            if mode == "stream":
                                try:
                                    text, end_ms = stream_result(rpc, s, pcm, lang, args.layout, args.pace)
                                except AssertionError as error:
                                    error.add_note(f"build={label}, iteration={iteration}, session={s}")
                                    raise
                            else:
                                text = rpc.call("stt.transcribe", wav_params(pcm, lang))["text"]
                                end_ms = None
                            elapsed = (time.perf_counter() - start) * 1000
                            expected, result = words(item["reference"], lang), words(text, lang)
                            rows.append(dict(version=label, mode=mode, sample=item["wav"], lang=lang,
                                level=level, iteration=iteration, ms=round(elapsed,3),
                                end_ms=None if end_ms is None else round(end_ms,3),
                                cpu_ms=round(cpu_time(rpc)-cpu,3), duration_ms=len(pcm)/32,
                                words=len(expected), edits=edits(expected,result), empty=not result,
                                first=bool(expected and result and expected[0]==result[0]), text=text))
    for label,rpc in version.items():
        requests = [r for r in rows if r["version"]==label]
        decoded = [r for r in rpc.diagnostics if r.get("event")=="stt_done"]
        completed = iter(r for r in rpc.diagnostics if r.get("event")=="stt_final")
        for row,event in zip(requests,decoded,strict=True):
            row["decode_ms"]=event["decode_us"]/1000
            row["rtf"]=row["decode_ms"]/row["duration_ms"]
            if row["mode"]=="stream" and label!="0.4.0":
                row["queue_ms"]=next(completed)["queued_peak_ms"]
    return {key: round(rpc.init_ms, 2) for key,rpc in version.items()}


def summary(rows):
    for label, mode, level in sorted({(r["version"],r["mode"],r["level"]) for r in rows}):
        part=[r for r in rows if (r["version"],r["mode"],r["level"])==(label,mode,level) and r["lang"]=="ru"]
        if not part:
            continue
        latency=sorted(r["end_ms"] if mode=="stream" else r["ms"] for r in part)
        denom=sum(r["words"] for r in part)
        wer=sum(r["edits"] for r in part)/denom if denom else 0
        cpu=statistics.median(r["cpu_ms"] for r in part)
        print(f"{label} {mode:9} level={level:g} N={len(part):2} empty={sum(r['empty'] for r in part):2} "
              f"WER={wer:.3f} p50={statistics.median(latency):.1f} "
              f"p95={latency[max(0,math.ceil(.95*len(latency))-1)]:.1f} cpu_p50={cpu:.1f} "
              f"RTF_p50={statistics.median(r['rtf'] for r in part):.3f}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("assets",type=Path)
    parser.add_argument("fixtures",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--repeat",type=int,default=2)
    parser.add_argument("--quiet",type=float,nargs="*",default=[])
    parser.add_argument("--layout",type=int,nargs="+",default=[640,320,319,512,1600,1])
    parser.add_argument("--pace",type=float,default=0.5,help="Input pacing relative to real time")
    parser.add_argument("--review", action="store_true",
                        help="Compare two current builds and check every WAV and PCM transcript")
    parser.add_argument("--v2", action="store_true", help="Compare 0.5.0 and 0.5.0-v2 in both WAV decoders")
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--wav-only",action="store_true")
    modes.add_argument("--stream-only",action="store_true")
    args=parser.parse_args()
    if args.review:
        args.v2 = True
    corpus=json.loads((args.fixtures/"references.json").read_text(encoding="utf-8-sig"))
    rows=[]
    init=compare(args,corpus,rows)
    args.output.write_text(json.dumps(dict(init_ms=init,stream_pace=args.pace,runs=rows),
                         ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    summary(rows)
    paired = {}
    for row in rows:
        if args.review:
            key = (row["sample"], row["lang"], row["iteration"], row["mode"], row["level"])
            paired.setdefault(key, {})[row["version"]] = row["text"]
        elif row["mode"]=="stream" and row["lang"]=="ru":
            paired.setdefault((row["sample"],row["iteration"]),set()).add(row["text"])
    if args.review:
        assert paired and all(p.keys() == {"before", "after"} and p["before"] == p["after"]
                              for p in paired.values()), "Missing or different WAV/PCM transcripts"
        return
    assert all(len(texts)==1 for texts in paired.values()), "Streaming returned different text"


if __name__=="__main__":
    main()
