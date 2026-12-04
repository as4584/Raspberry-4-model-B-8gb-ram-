"""Simulated-call round 2 (2026-12-03): the round-1 fixes held over the real voice path (number correction,
'yes' to which-time, move to Tuesday same time, name carried to the moved booking). New failures, replayed
from what her ASR heard: names again - a garble with a contraction became the name, a garbled 'yeah'
renamed the caller, and a correction right after the message was ignored."""
from pathlib import Path

import pytest

from receptionist.booking import BookingStore
from receptionist.brain import Brain
from receptionist.profile import load_profile
from tests.test_brain import CALLER, FakeIntents, NOW


@pytest.fixture
def lex(tmp_path):
    prof = load_profile(str(Path(__file__).resolve().parents[1] / "deploy" / "business_profile.json"))
    return Brain(BookingStore(str(tmp_path / "lex.sqlite")), intents=FakeIntents(), clock=lambda: NOW, profile=prof)


def talk(b, *turns):
    return [b.handle(t, "call1", caller_id=CALLER) for t in turns]


def book(lex):
    r = talk(lex, "Can I book Monday at 10 am?", "Yeah.")
    assert r[-1].action == "booked" and "your name" in r[-1].speech.lower()


@pytest.mark.parametrize("garble", ["They've caused me.", "There's a Kowalski.", "We're good."])
def test_a_contraction_is_never_a_name(lex, garble):
    book(lex)
    r = talk(lex, garble)[-1]
    assert lex._names.get("call1") is None or "'" not in lex._names["call1"].split()[0]
    assert "they've" not in r.speech.lower() and "there's" not in r.speech.lower() and "we're" not in r.speech.lower()


@pytest.mark.parametrize("yes", ["Yay", "Yah.", "Ya."])
def test_a_garbled_yeah_at_the_name_check_keeps_the_name(lex, yes):
    book(lex)
    talk(lex, "Dave Kowalski.")
    r = talk(lex, yes)[-1]
    assert lex._names["call1"] == "Dave Kowalski" and lex.store.active()[0]["name"] == "Dave Kowalski"
    assert "yay" not in r.speech.lower()


def test_one_unexplained_word_at_the_name_check_asks_instead_of_renaming(lex):
    book(lex)
    talk(lex, "Dave Kowalski.")
    r = talk(lex, "Hence.")[-1]
    assert lex._names["call1"] == "Dave Kowalski"
    assert "?" in r.speech


def test_no_its_x_at_the_name_check_still_fixes_it(lex):
    book(lex)
    talk(lex, "Dave Kowalski.")
    r = talk(lex, "No, it's Dave Kowalczyk.")[-1]
    assert r.action == "name_fixed" and lex._names["call1"] == "Dave Kowalczyk"


def test_wait_its_x_after_the_message_fixes_the_saved_name(lex):
    talk(lex, "Can you take a message for Alex?", "Frank Ruffer", "Yes", "My website has been broken for weeks")
    if lex._msg.get("call1"):
        talk(lex, "Yes")
    assert lex.store.messages()[-1]["name"] == "Frank Ruffer"
    r = talk(lex, "Wait, it's Russo.")[-1]
    assert lex.store.messages()[-1]["name"] == "Frank Russo"
    assert "russo" in r.speech.lower()
