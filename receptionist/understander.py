"""The Understander (plan S3): a context-aware student model that says what the caller means, given what she
just asked. One int8 MiniLM pass reads "<asked>: <her words>" + what whisper heard and returns every act the
caller performed (ordered, with confidence) plus slot words found in the transcript (name, day, time, digits).

It only understands; it never books, reads numbers back or decides policy. Optional runtime like the intent
model (onnxruntime + tokenizers); load() raises if the bundle or runtime is missing."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


OPEN_SPEECH = "Thanks for calling LexMakesIt, this is the AI receptionist. How can I help you today?"

# What she last asked, as the context the Understander sees (brain actions grouped by the question).
ASKED = {
    "confirm": ("confirm_required", "confirm_again"),
    "name": ("booked", "ask_name", "rescheduled"),
    "name_check": ("name_taken", "name_fixed"),
    "number": ("ask_number", "read_back", "number_fixed"),
    "code": ("ask_code",),
    "message": ("ask_message", "message_detail"),
    "which_time": ("offer_slots", "ask_again", "ask_which", "ask_day", "no_slots"),
}


def asked_from(action: str | None, speech: str | None) -> str:
    """Like asked(), but reads her words where one action covers two questions."""
    s = (speech or "").lower()
    if "anything else" in s:
        return "anything_else"
    if "code" in s and "four digit" in s:
        return "code"
    if action is None:
        return "open"
    return asked(action)


def asked(action: str | None) -> str:
    for k, acts in ASKED.items():
        if action in acts:
            return k
    return "open"


@dataclass
class Understanding:
    acts: list[tuple[str, float]]
    slots: dict[str, str] = field(default_factory=dict)

    @property
    def top(self) -> str:
        return self.acts[0][0]

    @property
    def confidence(self) -> float:
        return self.acts[0][1]

    def has(self, act: str) -> bool:
        return any(a == act for a, _ in self.acts)


def acts_from(probs, names: list[str], floor: float = 0.5) -> list[tuple[str, float]]:
    ranked = sorted(((n, float(p)) for n, p in zip(names, probs)), key=lambda x: -x[1])
    kept = [(n, round(p, 3)) for n, p in ranked if p >= floor]
    return kept or [(ranked[0][0], round(ranked[0][1], 3))]


def slots_from(words: list[str], tags: list[str]) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    done: set[str] = set()
    cur = None
    for w, t in zip(words, tags):
        slot = t[2:] if t != "O" else None
        w = re.sub(r"^[^\w']+|[^\w']+$", "", w)
        if slot == "digits" and cur == "digits" and slot not in done:
            out[slot].append(w)                     # "148. 6." is one code said in pieces
        elif slot and (t.startswith("B-") or cur != slot):
            if slot in out:
                done.add(slot)                      # keep the first span of each slot
            cur = slot
            if slot not in done:
                out[slot] = [w]
        elif slot and slot == cur and slot not in done:
            out[slot].append(w)
        else:
            if cur:
                done.add(cur)
            cur = None
    return {k: ("".join(v) if k == "digits" else " ".join(v)) for k, v in out.items() if any(v)}


class OnnxUnderstander:
    def __init__(self, bundle: str, threads: int = 2):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        b = Path(bundle)
        meta = json.loads((b / "meta.json").read_text())
        self.acts, self.tags, self.max_len = meta["acts"], meta["tags"], meta["max_len"]
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.log_severity_level = 3
        self._np = np
        self._s = ort.InferenceSession(str(b / "understander.int8.onnx"), o, providers=["CPUExecutionProvider"])
        self._tok = Tokenizer.from_file(str(b / "tokenizer" / "tokenizer.json"))

    def understand(self, asked: str, she_said: str, heard: str) -> Understanding:
        np = self._np
        words = heard.split() or [""]
        e = self._tok.encode(f"{asked}: {she_said}".split(), words, is_pretokenized=True)
        ids, mask, types = e.ids[:self.max_len], e.attention_mask[:self.max_len], e.type_ids[:self.max_len]
        al, tl = self._s.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                                    "attention_mask": np.array([mask], dtype=np.int64),
                                    "token_type_ids": np.array([types], dtype=np.int64)})
        probs = 1 / (1 + np.exp(-al[0]))
        tags, prev = ["O"] * len(words), None
        for j, (seq, w) in enumerate(zip(e.sequence_ids[:self.max_len], e.word_ids[:self.max_len])):
            if seq == 1 and w is not None and w != prev:
                tags[w] = self.tags[int(tl[0, j].argmax())]
            prev = w if seq == 1 else None
        return Understanding(acts=acts_from(probs, self.acts), slots=slots_from(words, tags))


def load(bundle: str) -> OnnxUnderstander:
    return OnnxUnderstander(bundle)
