"""Loop-breaker (market research 2026-12-03: callers' top complaint about AI receptionists is getting stuck in
loops with no way to a person). A frustrated caller is a real person: never hang up on them, apologise and
take a message for Alex. A real caller who keeps getting misunderstood gets the same exit instead of the
same offer again."""
from tests.test_brain import CALLER, FakeIntents, NOW, talk  # noqa: F401  (fixture helpers)

import pytest

from receptionist.booking import BookingStore
from receptionist.brain import Brain


@pytest.fixture
def brain(tmp_path):
    sent = []
    b = Brain(BookingStore(str(tmp_path / "b.sqlite")), intents=FakeIntents(), clock=lambda: NOW, on_message=sent.append)
    b.sent = sent
    return b


MISSES = ["Can you do the thing with the flux capacitor?", "The flux capacitor, for my DeLorean?"]


@pytest.mark.parametrize("angry", ["Why can't you understand me?", "This is ridiculous, you're not listening",
                                   "You don't understand, forget it", "Ugh, stupid robot", "This is a waste of my time"])
def test_frustrated_caller_after_misses_gets_a_message_not_a_hangup(brain, angry):
    r = talk(brain, *MISSES, angry)[-1]
    assert r.action != "hangup"
    assert r.action == "ask_name"
    assert "sorry" in r.speech.lower() and "alex" in r.speech.lower() and "name" in r.speech.lower()


def test_frustration_on_the_first_turn_also_offers_the_way_out(brain):
    r = talk(brain, "You're not listening to me at all")[-1]
    assert r.action == "ask_name" and "sorry" in r.speech.lower()


def test_angry_caller_with_a_real_question_still_gets_the_answer(brain):
    r = talk(brain, "This is ridiculous, I've called three times already. Just tell me how much is a website?")[-1]
    assert r.action != "ask_name"
    assert "thousand" in r.speech.lower()


def test_real_caller_missed_three_times_is_taken_to_a_message(brain):
    r = talk(brain, "I need a website for my bakery but the thing with the flux capacitor?",
             "The flux capacitor, for my DeLorean?", "The capacitor that fluxes, you know?")
    assert r[0].action == "unknown" and r[1].action == "unknown"     # the existing guided offers first
    assert r[2].action == "ask_name" and "sorry" in r[2].speech.lower()


def test_the_way_out_ends_in_a_saved_message_and_an_alert(brain):
    talk(brain, *MISSES, "This is ridiculous, you're not listening")
    r = talk(brain, "Dana Morales", "Yes", "Tell him I need help with my website")
    assert r[-1].action in ("read_back", "message_taken")
    if r[-1].action == "read_back":
        r = talk(brain, "Yes")
    assert r[-1].action == "message_taken"
    assert brain.sent and brain.sent[-1]["name"] == "Dana Morales"
