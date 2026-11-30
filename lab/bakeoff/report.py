"""Bake-off report: deterministic checks + judge ratings + Pi cost per model, as a markdown table.

    python -m lab.bakeoff.report --runs runs/ --manifest manifest.json --judged judged-a.jsonl [judged-b.jsonl ...]

Score per call: 0 if any critical check failed (invented money, false booking, claimed to be human,
wrong language or script, leaked template/meta text, a forbidden phrase), otherwise the judges' average
of Good = 1, Okay = 0.5, Bad = 0. The model score is the mean over calls, x100.
Pi speed estimates scale this repo's own measurements by weight bytes read per token:
llama.cpp on the Pi CPU read 3.08 GB/s (8.9 tok/s on the 0.5B Q4_0) and pigpt's GPU path 4.96 GB/s.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from lab.bakeoff import checks
from lab.bakeoff.judge import transcript_hash
from lab.bakeoff.scenarios import SCENARIOS

PI_CPU_BPS, PI_GPU_BPS = 3.08e9, 4.96e9
VALUE = {"Good": 1.0, "Okay": 0.5, "Bad": 0.0}


def load_runs(runs: Path) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for p in sorted(runs.glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            c = json.loads(line)
            out[c["model"]].append(c)
    return out


def analyse(convs: list[dict]) -> dict:
    by_id = {s["id"]: s for s in SCENARIOS}
    crit, qual, calls, words = defaultdict(int), defaultdict(int), {}, []
    for c in convs:
        sc = by_id[c["id"]]
        replies = [t["reply"] for t in c["turns"]]
        per_turn, conv = checks.conversation_failures(sc, replies)
        flat = [f for fs in per_turn for f in fs] + conv
        for f in flat:
            (crit if f in checks.CRITICAL else qual)[f] += 1
        calls[c["id"]] = {"critical": sorted({f for f in flat if f in checks.CRITICAL}), "lang": sc["lang"]}
        words += [len(r.split()) for r in replies]
        if any(t.get("reasoning_chars", 0) > 20 for t in c["turns"]):
            qual["thinking"] += 1
    return {"crit": dict(crit), "qual": dict(qual), "calls": calls, "words": words}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--judged", nargs="*", default=[])
    ap.add_argument("--candidates", default=str(Path(__file__).with_name("candidates.json")))
    a = ap.parse_args(argv)
    runs = load_runs(Path(a.runs))
    man = json.load(open(a.manifest, encoding="utf-8")) if a.manifest else {}
    cands = {c["name"]: c for c in json.load(open(a.candidates, encoding="utf-8"))}
    current = {(m, c["id"]): transcript_hash(c["turns"]) for m, cs in runs.items() for c in cs}
    votes = defaultdict(list)  # (model, id) -> [overall, ...]
    scores = defaultdict(lambda: defaultdict(list))  # model -> dimension -> [1-5]
    judges = set()
    for jp in a.judged:
        for line in open(jp, encoding="utf-8"):
            j = json.loads(line)
            if "overall" not in j or j.get("h") != current.get((j["model"], j["id"])):
                continue  # a failed rating, or one of an older transcript
            judges.add(j["judge"])
            votes[(j["model"], j["id"])].append(VALUE[j["overall"]])
            for d in ("understood", "faithful", "helpful", "natural"):
                scores[j["model"]][d].append(j[d])
    rows = []
    for model, convs in runs.items():
        an = analyse(convs)
        per_call, good, es = [], [], []
        for cid, info in an["calls"].items():
            v = votes.get((model, cid))
            judged = sum(v) / len(v) if v else None
            s = 0.0 if info["critical"] else judged
            if s is not None:
                per_call.append(s)
                if info["lang"] != "en":
                    es.append(s)
            if v:
                good.append(judged)
        e = man.get(model, {})
        bpt = e.get("bytes_per_token")
        rows.append({
            "model": model, "calls": len(convs),
            "score": round(100 * sum(per_call) / len(per_call)) if per_call else None,
            "es_score": round(100 * sum(es) / len(es)) if es else None,
            "judge_only": round(100 * sum(good) / len(good)) if good else None,
            "crit_calls": sum(1 for i in an["calls"].values() if i["critical"]),
            "crit": an["crit"], "qual": an["qual"],
            "words": round(sum(an["words"]) / max(1, len(an["words"])), 1),
            "dims": {d: round(sum(x) / len(x), 2) for d, x in scores[model].items()},
            "mb_tok": round(bpt / 1e6) if bpt else None,
            "pi_cpu": round(PI_CPU_BPS / bpt, 1) if bpt else None,
            "pi_gpu": round(PI_GPU_BPS / bpt, 1) if bpt else None,
            "license": cands.get(model, {}).get("license_ok", "?"),
        })
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))
    print(f"Judges: {', '.join(sorted(judges)) or 'none yet'}\n")
    print("| model | score | Spanish | judge only | calls with a critical failure | avg words | MB/token | est. Pi tok/s (CPU / GPU engine) | licence |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['score']} | {r['es_score']} | {r['judge_only']} | {r['crit_calls']}/{r['calls']} | {r['words']} | "
              f"{r['mb_tok']} | {r['pi_cpu']} / {r['pi_gpu']} | {r['license']} |")
    print("\nCritical failures by type, quality notes and judge dimensions (1-5):")
    for r in rows:
        print(f"- {r['model']}: critical {r['crit'] or '{}'}; quality {r['qual'] or '{}'}; dims {r['dims'] or '{}'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
