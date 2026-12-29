"""Compare Classic builds over identical synthetic PCM. No access to a station."""
import argparse
import json
import math
from pathlib import Path
import runpy
import statistics
import time

lib = runpy.run_path(str(Path(__file__).with_name("compare-provider.py")))
parser = argparse.ArgumentParser(description=__doc__)
for field in ("baseline", "candidate", "assets", "corpus", "report"):
    parser.add_argument(field, type=Path)
parser.add_argument("--pause", type=int, default=768)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--repeat", type=int, default=1)
parser.add_argument("--pace", type=float, default=.25)
parser.add_argument("--suite", choices=["base", "long", "quiet", "wav", "tail"], default="base")
parser.add_argument("--quiet-speech", action="store_true")
profiles = ["fast", "balanced", "accurate"]
parser.add_argument("--profiles", nargs="+", choices=profiles, default=profiles)
args = parser.parse_args()
if not (args.repeat > 0 and math.isfinite(args.pace) and args.pace > 0):
    parser.error("Use a positive repeat count and pace.")
if not (1 <= args.threads <= 4 and 320 <= args.pause <= 1600 and args.pause % 32 == 0):
    parser.error("Expected 1-4 threads and a pause of 320-1600 ms in 32 ms steps.")
refs = json.loads((args.corpus / "references.json").read_text(encoding="utf-8-sig"))
if not refs or (args.suite == "long" and len(refs) != 10):
    parser.error("The corpus is empty or missing entries for the long suite.")
items = []
for entry in refs:
    gain = .003125 if args.suite == "quiet" else 1
    pcm = lib["read_wav"](args.corpus / entry["wav"], gain)
    if args.suite == "tail":
        end = 2 * round(16 * (entry["speech_end_ms"] + 400))
        if len(pcm) < end:
            parser.error("The tail suite needs 400 ms of trailing audio.")
        pcm = pcm[:end]
    items.append((entry["wav"], entry["reference"], pcm, entry.get("lang", "ru")))
if args.suite == "long":
    joined = []
    for ids in [[0, 4, 5, 6], [1, 2, 3, 9], [4, 6, 7, 8]]:
        audio = b"".join(items[j][2][:2 * round(16 * refs[j]["speech_end_ms"])] +
                         bytes(420 * 32) for j in ids[:-1]) + items[ids[-1]][2]
        joined.append((str(ids), " ".join(items[j][1] for j in ids), audio, "ru"))
    items = joined

rows = []
modes = ["online", "context"] if args.suite == "wav" else args.profiles
cases = [("0.5.1", args.baseline, m) for m in (modes if args.suite == "wav" else ["fast"])]
cases += [("0.6.0", args.candidate, m) for m in modes]
for version, exe, mode in cases:
    settings = dict(threads=args.threads, vad_pause_ms=args.pause, language="profile")
    if args.suite == "wav":
        settings.update(wav_decoder=mode, wav_beam=2)
    elif version == "0.6.0":
        settings.update(quality=mode, quiet_speech=args.quiet_speech)
    series = []
    with lib["tools"].RPC(exe.resolve(), args.assets.resolve(), settings) as rpc:
        for session, (name, ref, audio, lang) in enumerate(items * args.repeat, 1):
            start = time.perf_counter()
            if args.suite == "wav":
                text = rpc.call("stt.transcribe", lib["wav_params"](audio, lang))["text"]
            else:
                text, _ = lib["stream_result"](rpc, session, audio, lang, [640], args.pace)
            ms = (time.perf_counter() - start) * 1000
            wanted, got = (lib["words"](s, lang) for s in (ref, text))
            series.append(dict(version=version, mode=mode, name=name, ms=round(ms, 2),
                               text=text, words=len(wanted), edits=lib["edits"](wanted, got),
                               first=wanted[:1] != got[:1], last=wanted[-1:] != got[-1:],
                               empty=not got, samples=len(audio) // 2))
    done = [e for e in rpc.diagnostics if e["event"] == "stt_done"]
    final = [e for e in rpc.diagnostics if e["event"] == "stt_final"]
    for i, (row, e) in enumerate(zip(series, done, strict=True)):
        assert row["samples"] == e["samples"] and e["threads"] == args.threads
        assert e["vad_pause_ms"] == args.pause
        row.update(decode_ms=e["decode_us"] / 1000, refined=e.get("refined", False))
        if args.suite != "wav":
            assert final[i]["samples"] == row["samples"]
            row.update(end_ms=final[i]["end_us"] / 1000, queue_ms=final[i]["queued_peak_ms"],
                       flush_us=e.get("flush_us"))
    rows.extend(series)
    totals = {k: sum(r[k] for r in series) for k in ["words", "edits", "first", "last", "empty", "refined"]}
    times = sorted(r.get("end_ms", r["ms"]) for r in series)
    print(version, mode, totals, "p50/p95 ms", round(statistics.median(times), 2),
          round(times[math.ceil(.95*len(times))-1], 2), "total decode ms",
          round(sum(r["decode_ms"] for r in series)), flush=True)
args.report.write_text(json.dumps(dict(pace=args.pace, pause=args.pause, threads=args.threads,
                                      suite=args.suite, quiet_speech=args.quiet_speech, runs=rows), ensure_ascii=False, indent=2),
                       encoding="utf-8")
