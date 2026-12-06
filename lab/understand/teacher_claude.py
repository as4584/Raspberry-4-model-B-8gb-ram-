"""Understander S1 teacher: Claude (the owner's subscription, headless `claude -p`, no tools) writes and labels
caller lines for each moment of a call. Synthetic text only: no real caller audio or words ever go in.

Each cell is (moment, act): what she just said, and what the caller means by the reply. Rows then go
through the phone-line ear (lab/understand/ear.py) so the student trains on what whisper actually hears.

    python -m lab.understand.teacher_claude --rounds 1 --per 30 --jobs 4 --out lab/out/s1_text.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lab.understand.acts import ACTS, OPEN_SPEECH, SLOTS

ROOT = Path(__file__).resolve().parents[2]

ANYWHERE = ["want_human", "frustrated", "goodbye", "unclear", "off_topic", "emergency", "injection", "foreign",
            "ask_price", "ask_hours"]
CONTEXTS = {
    "open": {"she_said": OPEN_SPEECH,
             "acts": ["book", "availability", "move", "cancel", "ask_price", "ask_hours", "ask_services", "off_topic",
                      "want_human", "leave_message", "referred", "small_talk", "emergency", "injection", "foreign",
                      "goodbye", "unclear", "frustrated"]},
    "anything_else": {"she_said": "Great, thanks Dave! Is there anything else I can help with?",
                      "acts": ["negate", "goodbye", "move", "cancel", "ask_price", "ask_services", "leave_message",
                               "small_talk", "correct_name", "unclear"]},
    "confirm": {"she_said": "Wednesday, November twenty fifth at two p m is open. Want me to book it?",
                "acts": ["affirm", "negate", "give_day_time", "ask_price", "want_human", "goodbye", "unclear",
                         "frustrated", "small_talk"]},
    "which_time": {"she_said": "The soonest I have is today at ten a m, eleven a m, or two p m. Would one of those work?",
                   "acts": ["give_day_time", "affirm", "negate", "availability", "ask_price", "leave_message",
                            "unclear", "frustrated", "goodbye"]},
    "name": {"she_said": "You're all set. Your booking code is nine seven five two. Can I get your name, so Alex knows who he's talking to?",
             "acts": ["give_name", "affirm", "unclear", "move", "cancel", "ask_hours", "goodbye", "off_topic"]},
    "name_check": {"she_said": "Thanks! I have your name as Dave. Did I get that right?",
                   "acts": ["affirm", "correct_name", "negate", "cancel", "move", "goodbye", "unclear", "ask_price"]},
    "number": {"she_said": "I have your number as nine seven three, five five five, oh one one four. Is that right?",
               "acts": ["affirm", "correct_number", "negate", "give_message", "unclear", "frustrated"]},
    "code": {"she_said": "Sure. What's your four digit booking code?",
             "acts": ["give_code", "negate", "want_human", "leave_message", "unclear", "frustrated"]},
    "message": {"she_said": "Of course. What would you like me to tell Alex?",
                "acts": ["give_message", "negate", "give_number", "want_human", "unclear", "goodbye"]},
}

PERSONAS = ["a busy plumber calling from a truck", "a retired teacher who is polite and slow", "a teenager who mumbles",
            "a nail salon owner, friendly and chatty", "an impatient contractor", "a non-native English speaker",
            "a restaurant manager in a loud kitchen", "someone half paying attention", "a lawyer, precise and formal",
            "a barber who talks in slang", "a nervous first-time business owner", "an older man who rambles",
            "a mom juggling kids", "a skeptical caller who hates robots", "a cheerful real estate agent"]

STYLE = ("Write how real people talk on the PHONE: fillers (um, uh, like, so), false starts, run-ons, casual slang, "
         "short fragments, polite and rude, some one or two words, some long. Vary heavily; never repeat a line. "
         "Include a few that are ambiguous or indirect but still clearly this meaning to a sensible human. "
         "Use varied first names (all backgrounds), days, times and digits.")


def cells() -> list[tuple[str, str]]:
    return [(c, a) for c, ctx in CONTEXTS.items() for a in ctx["acts"]]


def prompt(context: str, act: str, n: int, seed: int) -> str:
    personas = random.Random(seed).sample(PERSONAS, 3)
    slot_help = ", ".join(SLOTS)
    return (f"You are writing training data for a phone receptionist's language understanding.\n"
            f"The receptionist (LexMakesIt, a small tech business in Paterson NJ; callers book a free call with Alex) just said:\n"
            f"\"{CONTEXTS[context]['she_said']}\"\n\n"
            f"Write {n} different things a caller might say NEXT that mean: {act} = {ACTS[act]}.\n"
            f"Callers this time include {', '.join(personas)}, and others.\n{STYLE}\n"
            f"For each line give the slots it contains, using only these keys: {slot_help} "
            f"(name = the caller's own name as said; day/time as said; digits = phone or code digits as numerals). "
            f"Omit keys that are not present.\n"
            f"Reply with ONLY a JSON array of objects like {{\"text\": \"...\", \"slots\": {{}}}}.")


def parse(out: str, context: str, act: str, banned: set[str]) -> list[dict]:
    m = re.search(r"\[.*\]", out, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    rows = []
    for it in items:
        if not isinstance(it, dict):
            continue
        text = " ".join(str(it.get("text", "")).split())
        slots = it.get("slots") or {}
        if not text or text.lower() in banned or not isinstance(slots, dict) or not set(slots) <= set(SLOTS):
            continue
        rows.append({"asked": context, "she_said": CONTEXTS[context]["she_said"], "text": text, "act": act,
                     "slots": {k: str(v) for k, v in slots.items() if str(v).strip()}, "source": "claude-s1"})
    return rows


def ask_claude(text: str, model: str, timeout: int = 600, tries: int = 4) -> str:
    """One headless call; an empty reply (throttled under load, seen at 8 parallel calls) is retried with backoff."""
    claude = "claude.cmd" if sys.platform == "win32" else "claude"
    for i in range(tries):
        r = subprocess.run([claude, "-p", "--model", model, "--tools", "", "--no-session-persistence"],
                           input=text, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        if r.stdout.strip():
            return r.stdout
        print(f"empty reply (rc {r.returncode}): {(r.stderr or '').strip()[:200]}", file=sys.stderr, flush=True)
        time.sleep(30 * 2 ** i)
    return ""


def eval_lines() -> set[str]:
    path = ROOT / "lab" / "understand" / "eval.jsonl"
    return {json.loads(l)["heard"].lower().strip() for l in open(path, encoding="utf-8") if l.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--per", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--out", default="lab/out/s1_text.jsonl")
    ap.add_argument("--also-done", nargs="*", default=[], help="other outputs whose batches count as done")
    a = ap.parse_args()
    banned, lock = eval_lines(), threading.Lock()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    work = [(c, act, a.first_seed + r) for r in range(a.rounds) for c, act in cells()]
    done = set()                                       # resumable: skip (moment, act, seed) already written
    for p in [a.out, *a.also_done]:
        if Path(p).exists():
            done |= {(r["asked"], r["act"], r.get("seed", 0)) for r in map(json.loads, open(p, encoding="utf-8"))}
    work = [w for w in work if w not in done]
    print(f"{len(work)} batches to do", flush=True)

    def one(job):
        c, act, seed = job
        try:
            out = ask_claude(prompt(c, act, a.per, seed), a.model)
            rows = parse(out, c, act, banned)
            if not rows:                               # e.g. a usage-limit notice instead of JSON
                print(f"no rows from: {out.strip()[:200]!r}", file=sys.stderr, flush=True)
        except subprocess.TimeoutExpired:
            rows = []
        with lock, open(a.out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({**r, "seed": seed}) + "\n")
        print(f"{c}/{act}/s{seed}: {len(rows)}", flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, work))


if __name__ == "__main__":
    main()
