"""Simulated-call round 1 (2026-12-03): Claude played callers over the real voice path on the Pi (Piper caller
voices, phone audio, her real whisper + brain + booking store). Each test replays what her ASR actually heard.
All tools worked (bookings, moves, messages, calendar, alerts; 0 server errors); these are the conversation
failures, ranked by harm: a wrong callback number, a lost name, a garble taken as a name."""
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


def talk(b, *turns):
    return [b.handle(t, "call1", caller_id=CALLER) for t in turns]


def test_f9_number_correction_after_read_back_fixes_the_number_not_the_message(lex):
    talk(lex, "Forget it. Just had them call me.", "Frank Russo")
    r = talk(lex, "No call myself 973 555 0114")[-1]
    assert "oh one one four" in r.speech
    r = talk(lex, "No 0142 42")[-1]
    assert r.action != "message_taken"
    assert "oh one four two" in r.speech                       # reads the corrected number back
    r = talk(lex, "My website has been broken for weeks")
    if r[-1].action == "read_back":
        r = talk(lex, "Yes")
    msg = lex.store.messages()[-1]
    assert msg["callback"] == "9735550142" and "broken" in msg["body"]


def test_f7_name_given_before_booking_is_saved_on_the_booking(lex):
    talk(lex, "Hi. This is Dave from Riverside Auto. I'd like to set up a call with Alex Monday morning.")
    r = talk(lex, "10 am", "Yeah.")
    assert r[-1].action == "booked"
    (row,) = lex.store.active()
    assert row["name"] == "Dave"


def test_f7_moved_booking_keeps_the_name(lex):
    talk(lex, "Hi. This is Dave from Riverside Auto. I'd like to set up a call with Alex Monday morning.", "10 am", "Yeah.")
    r = talk(lex, "Can we move it to Tuesday at 10?", "Yeah. Do that.")
    assert r[-1].action == "rescheduled"
    (row,) = lex.store.active()
    assert row["name"] == "Dave"


@pytest.mark.parametrize("garble", ["I'm your bookhead.", "I'm high.", "I'm made chum.", "I'm here."])
def test_f3_a_garbled_um_is_never_taken_as_a_name(lex, garble):
    talk(lex, "Can I book tomorrow at ten?")
    talk(lex, garble)
    assert lex._names.get("call1") is None
    r = talk(lex, "Yes")[-1]
    assert r.action == "booked" and "can i get your name" in r.speech.lower()     # asks, instead of a garble
    assert lex._names.get("call1") is None


def test_f6_move_to_the_day_said_last(lex):
    talk(lex, "Can I book Monday at 10 am?", "Yes")
    r = talk(lex, "Actually... Shoot, I've got something Monday. can we move it to Tuesday? same time")[-1]
    assert "tuesday" in r.speech.lower() and "monday i have" not in r.speech.lower()


def test_f5_yes_to_which_time_asks_for_the_time(lex):
    talk(lex, "Hi. This is Dave. I'd like to set up a call with Alex Monday morning.")
    r = talk(lex, "Tense good.")[-1]
    assert r.action == "ask_again"
    r = talk(lex, "Yes, please.")[-1]
    assert r.action != "confirm_required" and "time" in r.speech.lower()


@pytest.mark.parametrize("said", ["Yeah, hi. I got a lens-keeping company. I need a quote on a website. What's that run?",
                                  "Yeah, I paid somebody for a fight last year and it's been broken for weeks and nobody calls me back."])
def test_f1_no_what_can_i_help_you_with_after_they_said_it(lex, said):
    r = talk(lex, said)[-1]
    assert "what can i help you with" not in r.speech.lower()


def test_f8_are_you_even_listening_is_frustration(lex):
    talk(lex, "Yeah, I paid somebody for a fight last year and it's been broken for weeks and nobody calls me back.")
    r = talk(lex, "Are you even listening? I don't want a sales call. I need somebody to fix it.")[-1]
    assert r.action == "ask_name" and "sorry" in r.speech.lower()


def test_f2_told_to_call_is_not_asking_for_the_number(lex):
    r = talk(lex, "I'm high. My friend said to call you guys.")[-1]
    assert "five five one" not in r.speech and "two two seven" not in r.speech


def test_f10_summary_labels_website_pitch_as_services(lex):
    talk(lex, "Hi, yeah, I own a barber shop and I wanted to talk to somebody about getting a website.",
         "Can I book tomorrow at ten?", "Yes")
    s = lex.sent[-1]["summary"].lower()
    assert "ai receptionist" not in s and "services" in s
