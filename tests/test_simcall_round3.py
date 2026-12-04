"""Simulated-call round 3 (2026-12-03): the low-effort "um"-heavy caller again. The round-1/2 fixes held (the
referral welcome, no garbled name, booking + name + calendar + alert, 0 server errors). New conversation
failures, replayed from her ASR: a garbled "yes" while a booking waited for one dropped the booking and
looped the same offer; "um yeah" wasn't a yes; the services blurb twice in a row; a garble at the name
check left it."""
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


def pending(lex):
    r = talk(lex, "Yeah, whatever soon is.")[-1]
    if r.action != "confirm_required":
        r = talk(lex, "Can I book tomorrow at ten?")[-1]
    assert r.action == "confirm_required"


@pytest.mark.parametrize("garble", ["in the main cham.", "And then make sure.", "Am I made chum?"])
def test_a_garble_while_a_booking_waits_for_yes_asks_again_and_keeps_it(lex, garble):
    pending(lex)
    r = talk(lex, garble)[-1]
    assert r.action == "confirm_again" and "yes" in r.speech.lower() and "ten" in r.speech.lower()
    assert talk(lex, "Yes")[-1].action == "booked"


@pytest.mark.parametrize("yes", ["um yeah, pocket", "Uh, yeah, book it.", "Um, yes."])
def test_um_yeah_is_a_yes(lex, yes):
    pending(lex)
    assert talk(lex, yes)[-1].action == "booked"


def test_never_the_same_offer_twice_in_a_row(lex):
    r = talk(lex, "Can you do the thing with the flux capacitor?", "The flux capacitor, for my DeLorean?",
             "The capacitor that fluxes?")
    assert r[1].speech != r[2].speech


def test_no_services_blurb_right_after_the_welcome(lex):
    r = talk(lex, "Amhai. My friend said to call you guys.",
             "Hello. Oh, I don't know something about a website, I guess.")
    assert "glad they sent you" in r[0].speech.lower()
    assert "custom apps" not in r[1].speech.lower() and "website" in r[1].speech.lower()


def test_a_garble_at_the_name_check_asks_if_it_was_a_yes(lex):
    talk(lex, "Can I book tomorrow at ten?", "Yes", "Kayla Brooks.")
    r = talk(lex, "And then make sure.")[-1]
    assert "was that a yes" in r.speech.lower()
    r = talk(lex, "Yes")[-1]
    assert lex.store.active()[0]["name"] == "Kayla Brooks"
