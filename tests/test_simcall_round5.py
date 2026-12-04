"""Simulated-call round 5 (2026-12-03), verification calls: a full booking passed end to end (price, Wednesday
afternoon, name, calendar, alert, 0 server errors). Cancelling by code failed - also on the live code
(origin/real-call-latency): after "What's your four digit booking code?" the code itself ("4831", "Ah, 4831.")
got "Sorry, I didn't quite catch that", so a caller could not cancel at all."""
from pathlib import Path

import pytest

from receptionist.booking import BookingStore
from receptionist.brain import Brain
from receptionist.profile import load_profile
from tests.test_brain import CALLER, FakeIntents, NOW


@pytest.fixture
def lex(tmp_path):
    prof = load_profile(str(Path(__file__).resolve().parents[1] / "deploy" / "business_profile.json"))
    sent = []
    b = Brain(BookingStore(str(tmp_path / "lex.sqlite")), intents=FakeIntents(), clock=lambda: NOW, profile=prof,
              on_message=sent.append)
    b.sent = sent
    return b


def booked_code(lex):
    for u in ("Can I book Wednesday at 2 pm?", "Yes"):
        lex.handle(u, "first", caller_id=CALLER)
    return lex.store.active()[0]["code"]


@pytest.mark.parametrize("say", ["{c}", "Ah, {c}.", "{spaced}", "It's {c}.", "Uh, {words}."])
def test_the_code_after_she_asks_for_it_cancels(lex, say):
    code = booked_code(lex)
    words = " ".join(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][int(d)] for d in code)
    r = lex.handle("Hi, I booked a call with Alex for Wednesday, but something came up. I need to cancel it.", "again", CALLER)
    assert r.action == "ask_code"
    r = lex.handle(say.format(c=code, spaced=" ".join(code), words=words), "again", CALLER)
    assert r.action == "cancelled"
    assert lex.store.active() == []


def test_a_wrong_code_does_not_cancel_and_says_so(lex):
    code = booked_code(lex)
    wrong = "0000" if code != "0000" else "1111"
    lex.handle("I need to cancel my appointment.", "again", CALLER)
    r = lex.handle(wrong, "again", CALLER)
    assert r.action != "cancelled" and len(lex.store.active()) == 1
    assert "code" in r.speech.lower() or "find" in r.speech.lower()


def test_a_wrong_code_twice_offers_a_message_instead_of_looping(lex):
    booked_code(lex)
    lex.handle("I need to cancel my appointment.", "again", CALLER)
    lex.handle("0000", "again", CALLER)
    r = lex.handle("0000", "again", CALLER)
    assert r.action == "not_found" and "message" in r.speech.lower()


def test_a_cancellation_alerts_the_owner(lex):
    code = booked_code(lex)
    lex.handle("I need to cancel my appointment.", "again", CALLER)
    lex.handle(code, "again", CALLER)
    alert = lex.sent[-1]
    assert alert["kind"] == "cancellation" and alert["callback"] == CALLER
    assert "cancel" in alert["summary"].lower()
