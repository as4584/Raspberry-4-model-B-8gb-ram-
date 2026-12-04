"""Understander S2 data: two-annotator labels (lab/understand/audit.py --all) joined with what the phone-line ear
heard (lab/understand/ear.py). Slot words are tagged inside the transcript only where they survived ASR,
so the student learns to find "Mike" in "Sorry, it's Mike, not Dave." and to leave a destroyed name alone.

One seed is held out as dev; eval.jsonl lines are never trained on."""
from __future__ import annotations

import difflib
import re
import zlib

from lab.understand.acts import ACTS, SLOTS

ACT_LIST = list(ACTS)
TAGS = ["O"] + [f"{p}-{s}" for s in SLOTS for p in ("B", "I")]
NUM = {"zero", "oh", "o", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}


def context_text(asked: str, she_said: str) -> str:
    return f"{asked}: {she_said}"


def _key(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def _best_span(words: list[str], value: str, floor: float = 0.8) -> tuple[int, int] | None:
    target = " ".join(_key(w) for w in value.split())
    n = len(value.split())
    best, at = floor, None
    for size in {n, n + 1, max(1, n - 1)}:
        for i in range(len(words) - size + 1):
            got = " ".join(_key(w) for w in words[i:i + size])
            r = difflib.SequenceMatcher(None, got, target).ratio()
            if r > best or (r == best and at and size < at[1] - at[0]):
                best, at = r, (i, i + size)
    return at


def _digit_span(words: list[str]) -> tuple[int, int] | None:
    is_d = [bool(re.fullmatch(r"[\d-]+", _key(w))) or _key(w) in NUM for w in words]
    runs, i = [], 0
    while i < len(words):
        if is_d[i]:
            j = i
            while j < len(words) and is_d[j]:
                j += 1
            runs.append((i, j)); i = j
        else:
            i += 1
    return max(runs, key=lambda r: r[1] - r[0]) if runs else None


def bio(heard: str, slots: dict) -> tuple[list[str], list[str]]:
    words = heard.split()
    tags = ["O"] * len(words)
    for slot, value in slots.items():
        if slot not in SLOTS or not str(value).strip():
            continue
        span = _digit_span(words) if slot == "digits" else _best_span(words, str(value))
        if span and all(t == "O" for t in tags[span[0]:span[1]]):
            for k in range(*span):
                tags[k] = ("B-" if k == span[0] else "I-") + slot
    return words, tags


def build(labeled: list[dict], heard: list[dict], eval_lines: set[str], dev_seed: int = 7):
    ears = {(h["asked"], h["text"]): h["heard"] for h in heard}
    train, dev, seen = [], [], set()
    by_seed = any(r.get("seed") == dev_seed for r in labeled)   # until that round is labelled: 10% by hash
    for r in labeled:
        h = ears.get((r["asked"], r["text"]))
        if h is None or not h.strip() or h.lower().strip() in eval_lines or (r["asked"], h) in seen:
            continue
        seen.add((r["asked"], h))
        words, tags = bio(h, r.get("slots", {}))
        row = {"context": context_text(r["asked"], r["she_said"]), "heard": h, "acts": r["acts"],
               "words": words, "tags": tags, "asked": r["asked"]}
        held = r.get("seed") == dev_seed if by_seed else zlib.crc32(r["text"].encode()) % 10 == 0
        (dev if held else train).append(row)
    return train, dev
