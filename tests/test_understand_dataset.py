"""Understander S2 data: join the two-annotator labels with what the ear heard, tag slot words inside the
garbled transcript (only where they survived ASR), and split so nothing in the eval set is trained on."""
from lab.understand.dataset import ACT_LIST, TAGS, bio, build, context_text


def test_context_text_puts_the_question_first():
    assert context_text("confirm", "Want me to book it?") == "confirm: Want me to book it?"


def test_bio_tags_a_name_that_survived_asr():
    words, tags = bio("Sorry, it's Mike, not Dave.", {"name": "Mike"})
    assert words == ["Sorry,", "it's", "Mike,", "not", "Dave."]
    assert tags == ["O", "O", "B-name", "O", "O"]


def test_bio_tags_a_slightly_misheard_name_and_multiword_slots():
    words, tags = bio("This is Kevin Browne, Tuesday at ten.", {"name": "Kevin Brown", "day": "Tuesday", "time": "ten"})
    assert tags == ["O", "O", "B-name", "I-name", "B-day", "O", "B-time"]


def test_bio_leaves_a_name_asr_destroyed_untagged():
    _, tags = bio("Hi, here's speaking.", {"name": "Keisha"})
    assert set(tags) == {"O"}


def test_bio_tags_digits_spoken_or_written():
    _, tags = bio("It's 4 8 3 1.", {"digits": "4831"})
    assert tags == ["O", "B-digits", "I-digits", "I-digits", "I-digits"]


def test_build_joins_labels_to_heard_and_holds_out_a_seed_and_eval_lines():
    labeled = [{"asked": "confirm", "she_said": "Book it?", "text": "yeah do it", "act": "affirm", "acts": ["affirm"],
                "slots": {}, "seed": 1},
               {"asked": "confirm", "she_said": "Book it?", "text": "sure", "act": "affirm", "acts": ["affirm"],
                "slots": {}, "seed": 7},
               {"asked": "confirm", "she_said": "Book it?", "text": "absolutely", "act": "affirm", "acts": ["affirm"],
                "slots": {}, "seed": 1}]
    heard = [{"asked": "confirm", "text": "yeah do it", "heard": "Yeah, do it."},
             {"asked": "confirm", "text": "sure", "heard": "Sure."},
             {"asked": "confirm", "text": "absolutely", "heard": "Absolutely."}]
    train, dev = build(labeled, heard, eval_lines={"absolutely."}, dev_seed=7)
    assert [r["heard"] for r in train] == ["Yeah, do it."] and [r["heard"] for r in dev] == ["Sure."]
    assert train[0]["acts"] == ["affirm"] and train[0]["context"] == "confirm: Book it?"
    assert "affirm" in ACT_LIST and "B-name" in TAGS
