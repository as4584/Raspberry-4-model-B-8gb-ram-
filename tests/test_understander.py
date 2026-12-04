"""Understander runtime (plan S3): the student's outputs become what the brain acts on — the caller's acts
in order with confidence, and slot values read off the heard words. Model-free parts here; the ONNX
bundle is exercised when UNDERSTANDER_DIR points at one."""
import os

import pytest

from receptionist.understander import Understanding, acts_from, slots_from


def test_slots_read_tagged_words_and_strip_punctuation():
    words = ["Sorry,", "it's", "Mike", "Davis,", "not", "Dave."]
    tags = ["O", "O", "B-name", "I-name", "O", "O"]
    assert slots_from(words, tags) == {"name": "Mike Davis"}


def test_slots_keep_the_first_span_and_join_digits():
    words, tags = ["4", "8", "3", "1", "and", "Tuesday"], ["B-digits", "I-digits", "I-digits", "I-digits", "O", "B-day"]
    assert slots_from(words, tags) == {"digits": "4831", "day": "Tuesday"}


def test_an_inside_tag_without_a_begin_still_starts_a_span():
    assert slots_from(["it's", "Mike"], ["O", "I-name"]) == {"name": "Mike"}


def test_acts_are_ordered_by_confidence_above_the_floor_and_never_empty():
    acts = ["affirm", "goodbye", "unclear"]
    assert acts_from([0.9, 0.7, 0.1], acts, floor=0.5) == [("affirm", 0.9), ("goodbye", 0.7)]
    assert acts_from([0.2, 0.3, 0.1], acts, floor=0.5) == [("goodbye", 0.3)]


def test_understanding_top_and_has():
    u = Understanding(acts=[("affirm", 0.9), ("goodbye", 0.7)], slots={})
    assert u.top == "affirm" and u.confidence == 0.9 and u.has("goodbye") and not u.has("cancel")


@pytest.mark.skipif(not os.environ.get("UNDERSTANDER_DIR"), reason="needs a trained bundle")
def test_real_bundle_understands_a_correction():
    from receptionist.understander import load
    u = load(os.environ["UNDERSTANDER_DIR"]).understand("name_check", "Thanks! I have your name as Dave. Did I get that right?",
                                                         "No, sorry, it's Mike.")
    assert u.top in ("correct_name", "negate") and u.slots.get("name") == "Mike"


def test_adjacent_digit_spans_merge_like_a_spoken_code():
    assert slots_from(["Ah,", "148.", "6."], ["O", "B-digits", "B-digits"]) == {"digits": "1486"}
