"""Compare two Classic providers offline, alternating playback order in each round."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import runpy
from statistics import median

lib = runpy.run_path(str(Path(__file__).with_name("compare-provider.py")))
parser = argparse.ArgumentParser(description=__doc__)
for field in ("baseline", "candidate", "assets", "report"):
    parser.add_argument(field, type=Path)
parser.add_argument("--repeat", type=int, default=6)
parser.add_argument("--pace", type=float, default=1)
parser.add_argument("--corpus", type=Path)
parser.add_argument("--profile", choices=("fast", "balanced", "accurate"), default="fast")
args = parser.parse_args()
if args.repeat < 2 or args.repeat % 2 or args.pace < 0 or not math.isfinite(args.pace):
    parser.error("Use an even repeat count >= 2 and non-negative finite pace.")

if args.corpus:
    refs = json.loads((args.corpus / "references.json").read_text(encoding="utf-8-sig"))
    items = [(r["pcm"], lib["read_pcm"](args.corpus / r["pcm"]), r.get("lang", "ru")) for r in refs]
else:
    fixtures = Path(__file__).resolve().parents[1] / "tests/fixtures"
    items = [(p.name, lib["read_pcm"](p), "ru") for p in sorted(fixtures.glob("*.pcm"))]
if not items:
    parser.error("No PCM files in the selected suite.")

settings = dict(quality=args.profile, threads=4, vad_pause_ms=768, language="profile")
labels = ("baseline", "candidate")
rows = {k: [] for k in labels}
with ExitStack() as stack:
    clients = {}
    for k in labels:
        rpc = lib["tools"].RPC(getattr(args, k).resolve(), args.assets.resolve(), settings)
        clients[k] = stack.enter_context(rpc)
    # Warm up each decoder once. Do not include the first session in timings.
    for client in clients.values():
        lib["stream_result"](client, 1, items[0][1], items[0][2], [640], args.pace)
    for i in range(args.repeat):
        for j, (name, pcm, lang) in enumerate(items):
            session = i * len(items) + j + 2
            for k in (labels if (i + j) % 2 == 0 else labels[::-1]):
                text, wall = lib["stream_result"](clients[k], session, pcm, lang, [640], args.pace)
                rows[k].append(dict(name=name, session=session, round=i, text=text, wall_ms=wall))
        assert all(not rpc.network_calls for rpc in clients.values())
        print("round", i + 1, flush=True)

for k, client in clients.items():
    done = {e["session"]: e for e in client.diagnostics if e["event"] == "stt_done"}
    final = {e["session"]: e for e in client.diagnostics if e["event"] == "stt_final"}
    assert len(done) == len(final) == len(rows[k]) + 1
    assert not any(e["event"] == "stt_discard" for e in client.diagnostics)
    for row in rows[k]:
        decoded = done[row["session"]]
        end = final[row["session"]]
        assert decoded["threads"] == 4 and decoded["vad_pause_ms"] == 768
        assert decoded["samples"] == end["samples"]
        row.update(end_ms=end["end_us"] / 1000, decode_ms=decoded["decode_us"] / 1000,
                   peak=end["queued_peak_ms"])
    print(k, "streams", len(rows[k]), "peak", max(r["peak"] for r in rows[k]))
    for metric in ("end_ms", "decode_ms", "wall_ms"):
        values = sorted(r[metric] for r in rows[k])
        p95 = values[math.ceil(len(values) * .95) - 1]
        print(metric, "p50", round(median(values), 3), "p95", round(p95, 3))

args.report.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
errors = [(a["name"], a["session"]) for a, b in zip(*rows.values(), strict=True)
          if a["text"] != b["text"]]
assert not errors, errors
print("All transcripts identical.")
