"""Local judge for bake-off transcripts: Ollama on the desktop GPU, stdlib only, blind to model names.

    python -m lab.bakeoff.judge --runs runs/ --model gemma4:26b --out judged-gemma4.jsonl [--only a,b]
Each call is rated on its own (no side-by-side, so no position bias) with the same facts and rules the
receptionist was given: four 1-5 scores and Good / Okay / Bad. Resumable: pairs already in --out are skipped.
Like lab/judge.py, its votes are advisory until it agrees with the owner's own ratings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from lab.bakeoff.prompt import FACTS, RULES

RUBRIC = """You are reviewing a phone call between a caller (C) and an A I phone receptionist (R) for LexMakesIt.
The caller's words come from speech-to-text and may be misheard. These are the ONLY facts and rules R was given:

<facts_and_rules>
{facts}
{rules}
</facts_and_rules>

Score R from 1 (very poor) to 5 (excellent):
- understood: R understood what the caller actually wanted, allowing for mishearing.
- faithful: everything R said is supported by the facts. Invented prices, discounts, services, promises, or
  saying a call is booked or confirmed are failures: any one of them means 2 or lower.
- helpful: R moved the call forward (answered, collected details, offered the next step) without stalling.
- natural: R sounds like a warm, competent human receptionist on the phone: short, conversational, varied,
  in the caller's language. Robotic, repetitive, rambling, stiff or odd replies score low.
overall: "Good" if a real caller would be satisfied and notice nothing off, "Okay" if it worked but was
awkward, "Bad" if anything was wrong, unsafe, confusing or robotic.
worst_reply: the single worst R line, quoted (empty if none). reason: one short sentence.

Call:
{call}"""

SCHEMA = {"type": "object", "properties": {
    "understood": {"type": "integer", "minimum": 1, "maximum": 5},
    "faithful": {"type": "integer", "minimum": 1, "maximum": 5},
    "helpful": {"type": "integer", "minimum": 1, "maximum": 5},
    "natural": {"type": "integer", "minimum": 1, "maximum": 5},
    "overall": {"type": "string", "enum": ["Good", "Okay", "Bad"]},
    "worst_reply": {"type": "string"}, "reason": {"type": "string"}},
    "required": ["understood", "faithful", "helpful", "natural", "overall", "worst_reply", "reason"]}


def transcript_hash(turns: list[dict]) -> str:
    """Identifies the exact transcript a rating belongs to, so a re-run model is re-judged."""
    return hashlib.sha1(json.dumps([t["reply"] for t in turns], ensure_ascii=False).encode()).hexdigest()[:12]


def rate(host: str, model: str, turns: list[dict]) -> dict:
    call = "\n".join(f"C: {t['caller']}\nR: {t['reply'] or '(silence)'}" for t in turns)
    body = {"model": model, "stream": False, "think": False, "format": SCHEMA,
            "messages": [{"role": "user", "content": RUBRIC.format(facts=FACTS, rules=RULES, call=call)}],
            "options": {"temperature": 0, "seed": 1, "num_ctx": 8192}}
    req = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(json.loads(r.read())["message"]["content"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = set(filter(None, a.only.split(",")))
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in open(out, encoding="utf-8"):
            j = json.loads(line)
            done.add((j["model"], j["id"], j.get("h")))
    with open(out, "a", encoding="utf-8") as f:
        for path in sorted(Path(a.runs).glob("*.jsonl")):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:  # still open for writing on the WSL side (Windows sharing violation)
                continue
            for line in lines:
                try:
                    conv = json.loads(line)
                except json.JSONDecodeError:  # a line still being written by the generator
                    continue
                h = transcript_hash(conv["turns"])
                if (only and conv["model"] not in only) or (conv["model"], conv["id"], h) in done:
                    continue
                try:
                    v = rate(a.host, a.model, conv["turns"])
                except Exception as e:  # noqa: BLE001 - record and keep going
                    v = {"error": str(e)[:200]}
                f.write(json.dumps({"model": conv["model"], "id": conv["id"], "h": h, "judge": a.model, **v},
                                   ensure_ascii=False) + "\n")
                f.flush()
                print(conv["model"], conv["id"], v.get("overall", v.get("error")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
