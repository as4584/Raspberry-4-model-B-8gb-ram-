"""Understander shadow mode (plan S3): the brain asks the Understander what each turn means, with what she
last asked, but still acts on its own rules. Replies must be identical with or without it, a broken model
must never break a call, and the log carries act labels only, never the caller's words."""
import logging
import re

from receptionist.booking import BookingStore
from receptionist.brain import Brain
from receptionist.understander import Understanding
from tests.test_brain import CALLER, FakeIntents, NOW

TURNS = ["Can I book Wednesday at 2 pm?", "Yes", "Dave.", "Sorry, it's Mike."]


class Recorder:
    def __init__(self):
        self.seen = []

    def understand(self, asked, she_said, heard):
        self.seen.append((asked, she_said, heard))
        return Understanding(acts=[("affirm", 0.9)], slots={"name": "Secretname"})


class Broken:
    def understand(self, *a):
        raise RuntimeError("model gone")


def brain(tmp_path, name, **kw):
    return Brain(BookingStore(str(tmp_path / f"{name}.sqlite")), intents=FakeIntents(), clock=lambda: NOW, seed=1, **kw)


def talk(b):
    # Booking codes are random per store; everything else must match word for word.
    return [(r.action, re.sub(r"code is [a-z ]+\.", "code is X.", r.speech or ""))
            for r in (b.handle(t, "call1", caller_id=CALLER) for t in TURNS)]


def test_shadow_never_changes_what_she_does(tmp_path):
    assert talk(brain(tmp_path, "a", understander=Recorder())) == talk(brain(tmp_path, "b"))


def test_it_sees_what_she_last_asked_in_her_words(tmp_path):
    rec = Recorder()
    b = brain(tmp_path, "a", understander=rec)
    talk(b)
    assert rec.seen[0][0] == "open"
    assert rec.seen[1][0] == "confirm" and "book it" in rec.seen[1][1].lower()
    assert rec.seen[2][0] == "name" and rec.seen[3][0] == "name_check"
    assert rec.seen[3][2] == "Sorry, it's Mike."
    assert b.understood["call1"].top == "affirm"


def test_a_broken_model_never_breaks_the_call(tmp_path):
    assert talk(brain(tmp_path, "a", understander=Broken())) == talk(brain(tmp_path, "b"))


def test_the_log_has_labels_not_words(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="receptionist.brain"):
        talk(brain(tmp_path, "a", understander=Recorder()))
    text = caplog.text
    assert "understander" in text and "affirm" in text
    assert "Secretname" not in text and "Mike" not in text and "Wednesday" not in text


def test_a_re_ask_keeps_what_she_is_waiting_for(tmp_path):
    # Sim call 2026-12-05: after "Sorry, I didn't quite catch that" at the name question, the context fell
    # back to "open", so the next try at a name was read as a new request.
    rec = Recorder()
    b = brain(tmp_path, "a", understander=rec)
    for t in ["Can I book Wednesday at 2 pm?", "Yes", "for a sheet.", "Just put Ray."]:
        b.handle(t, "call1", caller_id=CALLER)
    assert [a for a, _, _ in rec.seen] == ["open", "confirm", "name", "name"]
