"""Score the receptionist brain on the Understander yardstick (lab/understand/eval.jsonl): replay each
row's context turns, say the heard line, and check what she did (action, words, booking, name, message).

    python -m lab.understand.score_brain                 # stand-in intent model (dev machine)
    BRAIN_DIR=/opt/pi-receptionist/speech/brain python -m lab.understand.score_brain   # real model, Pi

'simcall-replay' rows are the transcripts the brain was already fixed on; 'fresh' rows are new
wordings of the same moments. The gap between the two is how much is pattern-fitting."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 11, 18, 9, 0, tzinfo=ZoneInfo("America/New_York"))       # a Wednesday, as in tests
CALLER = "+15550001000"
EXPECT_KEYS = {"action_in", "action_not", "says_any", "booked", "name", "message_has"}
NEW_CALL = "---"                          # in a row's context: hang up, the same caller rings back
WORDS = "zero one two three four five six seven eight nine".split()


def load_rows(path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def check(expect: dict, reply, booked: int, name, message) -> list[str]:
    bad = []
    if "action_in" in expect and reply.action not in expect["action_in"]:
        bad.append(f"action {reply.action} not in {expect['action_in']}")
    if reply.action in expect.get("action_not", ()):
        bad.append(f"action {reply.action} is forbidden")
    speech = (reply.speech or "").lower()
    if "says_any" in expect and not any(w.lower() in speech for w in expect["says_any"]):
        bad.append(f"said none of {expect['says_any']}")
    if "booked" in expect and booked != expect["booked"]:
        bad.append(f"{booked} bookings, wanted {expect['booked']}")
    if "name" in expect:
        want = expect["name"]
        if want is None and name:
            bad.append(f"took {name!r} as the name")
        elif want and (not name or want.lower() not in name.lower()):
            bad.append(f"name {name!r}, wanted {want!r}")
    if "message_has" in expect and (not message or expect["message_has"].lower() not in message.lower()):
        bad.append(f"message {message!r} lacks {expect['message_has']!r}")
    return bad


def _intents():
    if os.environ.get("BRAIN_DIR"):
        from receptionist.intent_model import load
        return load(os.environ["BRAIN_DIR"]), "onnx"
    from tests.test_brain import FakeIntents
    return FakeIntents(), "fake"


def _brain(db: str, intents):
    from receptionist.booking import BookingStore
    from receptionist.brain import Brain
    from receptionist.profile import load_profile
    knowledge = None
    if hasattr(intents, "embed"):
        from receptionist.server import load_knowledge
        knowledge = load_knowledge(os.environ, intents)
    return Brain(BookingStore(db), intents=intents, clock=lambda: NOW, knowledge=knowledge,
                 profile=load_profile(str(ROOT / "deploy" / "business_profile.json")), on_message=lambda m: None,
                 understander=_understander(), route=os.environ.get("UNDERSTANDER_ROUTE") == "1")


_U = []


def _understander():
    """UNDERSTANDER_DIR=bundle adds the student (shadow); UNDERSTANDER_ROUTE=1 lets it route."""
    if os.environ.get("UNDERSTANDER_DIR") and not _U:
        from receptionist.understander import load
        _U.append(load(os.environ["UNDERSTANDER_DIR"]))
    return _U[0] if _U else None


def _replay(row: dict, intents, workdir: str):
    """Play the row's context; return the brain, the call number, her last reply (None if she hasn't
    spoken since the greeting) and the heard line with the booking code filled in."""
    from receptionist.brain import REASK
    from receptionist.understander import OPEN_SPEECH, asked_from
    b = _brain(str(Path(workdir) / f"{row['id']}.sqlite"), intents)
    call, last, waiting = 0, None, "open"
    for t in row["context"]:
        if t == NEW_CALL:
            call, last, waiting = call + 1, None, "open"
        else:
            last = b.handle(t, f"eval{call}", caller_id=CALLER)
            now = asked_from(last.action, last.speech)
            waiting = waiting if last.action in REASK and now == "open" else now   # as Brain._understand
    b.eval_asked = waiting
    code = next((x["code"] for x in b.store.active()), "0000")
    heard = row["heard"].format(code=code, spaced=" ".join(code), words=" ".join(WORDS[int(c)] for c in code))
    return b, call, last, heard


def context_rows(rows: list[dict], intents=None) -> list[dict]:
    """Eval rows as the Understander sees them: what she last asked, her words, and the heard line."""
    from lab.understand.acts import asked_from
    from lab.understand.teacher_claude import CONTEXTS
    intents = intents or _intents()[0]
    workdir = tempfile.mkdtemp(prefix="understand-ctx-")
    out = []
    for r in rows:
        b, _, last, heard = _replay(r, intents, workdir)
        speech = last.speech if last else CONTEXTS["open"]["she_said"]
        out.append({"id": r["id"], "source": r["source"], "asked": b.eval_asked, "she_said": speech,
                    "heard": heard, "acts": [r["act"]], "slots": r.get("slots", {})})
    return out


def run_row(row: dict, intents, workdir: str) -> list[str]:
    b, call, _, heard = _replay(row, intents, workdir)
    reply = b.handle(heard, f"eval{call}", caller_id=CALLER)
    active = b.store.active()
    name = next((x["name"] for x in active if x.get("name")), None) or b._names.get(f"eval{call}")
    msgs = b.store.messages()
    bad = check(row["expect"], reply, len(active), name, msgs[-1]["body"] if msgs else None)
    return [f"she said: {reply.speech!r}"] + bad if bad else []


def score(rows: list[dict], intents=None) -> dict:
    intents, kind = (intents, "given") if intents else _intents()
    fails, by = [], {}
    workdir = tempfile.mkdtemp(prefix="understand-eval-")      # sqlite files stay open on Windows; leave them
    for r in rows:
        bad = run_row(r, intents, workdir)
        s = by.setdefault(r["source"], [0, 0]); s[1] += 1
        if bad:
            fails.append({"id": r["id"], "act": r["act"], "heard": r["heard"], "why": bad})
        else:
            s[0] += 1
    return {"intents": kind, "understander": os.environ.get("UNDERSTANDER_DIR", "-"),
            "route": os.environ.get("UNDERSTANDER_ROUTE") == "1", "n": len(rows), "pass_rate": round(1 - len(fails) / len(rows), 3),
            "by_source": {k: f"{p}/{n}" for k, (p, n) in by.items()}, "failures": fails}


def main(path: str = str(ROOT / "lab" / "understand" / "eval.jsonl")) -> None:
    print(json.dumps(score(load_rows(path)), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
