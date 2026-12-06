"""Understander routing (plan S3): when the model is confident, the brain hears the plain phrasing its rules
already handle ("Yes.", "Wait, it's Mike.", "1486"), so every Tier-0 guard (confirm before commit, caller-ID
auth, digit parsing) still runs. Low confidence or an unmapped act leaves the caller's words untouched."""
import pytest

from receptionist.booking import BookingStore
from receptionist.brain import Brain, canonical
from receptionist.understander import Understanding
from tests.test_brain import CALLER, FakeIntents, NOW


def U(*acts, **slots):
    return Understanding(acts=list(acts), slots=slots)


@pytest.mark.parametrize("asked,u,said,want", [
    ("confirm", U(("affirm", 0.93)), "That's perfect, thanks.", "Yes."),
    ("confirm", U(("affirm", 0.6)), "That's perfect, thanks.", None),                 # not sure enough to book
    ("confirm", U(("negate", 0.9)), "Actually, never mind.", "No."),
    ("name_check", U(("correct_name", 0.9), name="Mike"), "wait its mike", "Wait, it's Mike."),
    ("name_check", U(("correct_name", 0.9)), "no that's wrong", None),                  # no name heard: let rules ask
    ("name", U(("give_name", 0.8), name="Lisa"), "You can put it under Lisa.", "It's Lisa."),
    ("name", U(("affirm", 0.72), name="Jim"), "Uh, Jim.", "It's Jim."),                 # a name slot is a name
    ("code", U(("give_code", 0.9), digits="1486"), "Ah, 148. 6.", "1486"),
    ("code", U(("give_code", 0.9), digits="148"), "Ah, 148.", None),                    # not four digits
    ("anything_else", U(("cancel", 0.85)), "Can you scratch that appointment?", "I need to cancel my appointment."),
    ("open", U(("cancel", 0.5)), "scratch that", None),
    ("open", U(("referred", 0.8)), "my cousin told me to give you a ring", "My friend said to call you."),
    ("open", U(("want_human", 0.8)), "Is Alex there?", "Can I talk to a person?"),
    ("open", U(("ask_hours", 0.8)), "When are you guys open?", "What are your hours?"),
    ("message", U(("cancel", 0.9)), "I need to cancel", None),                          # never rewrite a message body
    ("name_check", U(("correct_name", 0.69), name="mike"), "wait its mike", "Wait, it's Mike."),   # case never matters
    ("name", U(("give_name", 0.6), name="mcDonald jr"), "it's mcDonald jr", "It's McDonald Jr."),
    ("name", U(("affirm", 0.99)), "Yay.", "Okay."),                                     # no name heard: ask again
    ("name", U(("give_name", 0.45)), "Priyanka.", None),       # unsure, no name found: rules decide (no ask-again loop)
    ("open", U(("availability", 0.98), ("book", 0.78), day="next Monday"), "set something up for next Monday", "Can I book next Monday?"),
    ("open", U(("give_day_time", 0.95), day="Tuesday", time="10"), "Can I book Tuesday at 10?", "Can I book Tuesday at 10?"),
    ("confirm", U(("give_day_time", 0.9), time="three"), "No, can we do three instead?", None),   # a change, not a new booking
])
def test_canonical(asked, u, said, want):
    assert canonical(asked, u, said) == want


class Scripted:
    def __init__(self, table):
        self.table = table

    def understand(self, asked, she_said, heard):
        return self.table.get(heard, U(("off_topic", 0.1)))


def test_routing_fixes_a_name_correction_the_rules_miss(tmp_path):
    table = {"wait its mike": U(("correct_name", 0.9), name="Mike")}
    b = Brain(BookingStore(str(tmp_path / "r.sqlite")), intents=FakeIntents(), clock=lambda: NOW,
              understander=Scripted(table), route=True)
    for t in ["Can I book Wednesday at 2 pm?", "Yes", "Dave.", "wait its mike"]:
        b.handle(t, "c", caller_id=CALLER)
    assert b.store.active()[0]["name"] == "Mike"


def test_shadow_mode_does_not_route(tmp_path):
    table = {"wait its mike": U(("correct_name", 0.9), name="Mike")}
    b = Brain(BookingStore(str(tmp_path / "r.sqlite")), intents=FakeIntents(), clock=lambda: NOW,
              understander=Scripted(table))
    for t in ["Can I book Wednesday at 2 pm?", "Yes", "Dave.", "wait its mike"]:
        b.handle(t, "c", caller_id=CALLER)
    assert b.store.active()[0]["name"] != "Mike"
