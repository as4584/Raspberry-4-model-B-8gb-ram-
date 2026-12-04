"""Understander S1 label audit: a second, stronger Claude pass re-labels a random sample blind (it does not see
the teacher's label) and we measure agreement. Disagreements are written out for review; persistent
confusions become sharper act definitions or new eval rows.

    python -m lab.understand.audit --inp lab/out/s1_text.jsonl --n 200 --out lab/out/s1_audit.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lab.understand.acts import ACTS
from lab.understand.teacher_claude import ask_claude


def audit_prompt(batch: list[dict]) -> str:
    acts = "\n".join(f"- {k}: {v}" for k, v in ACTS.items())
    lines = "\n".join(f"{i}. She said: \"{r['she_said']}\"  Caller: \"{r['text']}\"" for i, r in enumerate(batch))
    return (f"Label what each phone caller means, given what the receptionist just said. Acts:\n{acts}\n\n"
            f"For each line list every act the caller performs, in the order she must handle them (1 to 3 acts; most "
            f"lines have 1). A filler word alone is not an act.\n\n"
            f"{lines}\n\nReply with ONLY a JSON array with one inner array of act names per line, in order.")


def parse_labels(out: str, n: int) -> list[list[str] | None]:
    m = re.search(r"\[.*\]", out, re.S)
    try:
        got = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        got = []
    got = [g if isinstance(g, list) and g and all(x in ACTS for x in g) else None for g in got]
    return got if len(got) == n else [None] * n


def merge(row: dict, labels: list[str] | None) -> dict | None:
    """Keep a line only when the blind second annotator also found the teacher's act; store its ordered acts."""
    return {**row, "acts": labels} if labels and row["act"] in labels else None


def relabel_all(rows: list[dict], model: str, keep: str, batch: int, jobs: int) -> None:
    """Second annotator over every row; resumable (rows already in KEEP or KEEP.dropped are skipped)."""
    seen = set()
    for p in (keep, keep + ".dropped"):
        if Path(p).exists():
            seen |= {(r["asked"], r["text"]) for r in map(json.loads, open(p, encoding="utf-8"))}
    todo = [r for r in rows if (r["asked"], r["text"]) not in seen]
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    lock, kept, dropped = threading.Lock(), [0], [0]

    def one(b):
        labels = parse_labels(ask_claude(audit_prompt(b), model), len(b))
        if all(lab is None for lab in labels):
            return                                        # failed call: leave for a resume, don't drop
        with lock, open(keep, "a", encoding="utf-8") as fk, open(keep + ".dropped", "a", encoding="utf-8") as fd:
            for r, lab in zip(b, labels):
                m = merge(r, lab)
                (fk if m else fd).write(json.dumps(m or {**r, "auditor": lab}) + "\n")
                kept[0] += bool(m); dropped[0] += not m
        print(f"kept {kept[0]} dropped {dropped[0]} of {len(todo)}", flush=True)

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, batches))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model", default="opus")
    ap.add_argument("--out", default="lab/out/s1_audit.jsonl")
    ap.add_argument("--all", metavar="KEEP", help="relabel every row; agreeing rows go to KEEP")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    rows = [json.loads(l) for p in a.inp for l in open(p, encoding="utf-8") if l.strip()]
    if a.all:
        return relabel_all(rows, a.model, a.all, a.batch, a.jobs)
    sample = random.Random(7).sample(rows, min(a.n, len(rows)))
    batches = [sample[i:i + 25] for i in range(0, len(sample), 25)]
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(lambda b: parse_labels(ask_claude(audit_prompt(b), a.model), len(b)), batches))
    agree, confusions, judged = 0, Counter(), 0
    with open(a.out, "w", encoding="utf-8") as f:
        for b, labels in zip(batches, results):
            for r, lab in zip(b, labels):
                if lab is None:
                    continue
                judged += 1
                if r["act"] in lab:
                    agree += 1
                else:
                    confusions[(r["act"], lab[0])] += 1
                    f.write(json.dumps({**r, "auditor": lab}) + "\n")
    print(json.dumps({"judged": judged, "agree": round(agree / max(1, judged), 3),
                      "top_confusions": [f"{t}->{a_}: {n}" for (t, a_), n in confusions.most_common(15)]}, indent=1))


if __name__ == "__main__":
    main()
