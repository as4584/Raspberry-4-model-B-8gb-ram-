"""Simulated-call round 4 (2026-12-03): new callers - a question-heavy salon owner who leaves an urgent message,
and a Spanish speaker on the live English-only ASR. Tools held (message saved with the right number, alert,
0 server errors). Conversation failures, replayed from her ASR: the price question got the pitch with no
price; the reason and urgency given with "have Alex call me" were dropped (asked again, not flagged urgent);
a foreign-language caller got an English booking offer and "Take your time"."""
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


@pytest.mark.parametrize("q", ["Hi, I run a nail salon in Plippen. How much would a website cost me?",
                               "I have a barbershop, what does a website cost?"])
def test_a_price_question_with_a_business_gets_the_price(lex, q):
    r = talk(lex, q)[-1]
    assert "thousand" in r.speech.lower()


def test_the_reason_given_with_call_me_is_the_message(lex):
    r = talk(lex, "Actually, can you just have Alex call me? It's kind of urgent. I'm opening a second location next month.",
             "Jasmine Patel", "Yes, this number is fine.")
    assert r[-1].action in ("message_taken", "read_back")
    if r[-1].action == "read_back":
        talk(lex, "Yes")
    msg = lex.store.messages()[-1]
    assert "second location" in msg["body"] and msg["status"] == "urgent"
    assert lex.sent[-1]["urgent"] is True


def test_a_bare_call_me_still_asks_what_to_tell_him(lex):
    r = talk(lex, "Can you have Alex call me?", "Jasmine Patel", "Yes, this number is fine.")
    assert r[-1].action == "ask_message"


@pytest.mark.parametrize("tag", ["(speaking foreign language) Thank you for your support.", "(speaking in foreign language)",
                                 "[speaking Spanish]"])
def test_a_foreign_language_caller_gets_a_bilingual_way_to_leave_a_message(lex, tag):
    r = talk(lex, tag)[-1]
    s = r.speech.lower()
    assert "lo siento" in s and "sorry" in s                     # both languages
    assert r.action == "ask_name" and "take your time" not in s and "soonest" not in s
