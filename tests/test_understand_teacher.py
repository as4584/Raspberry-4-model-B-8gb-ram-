"""Understander S1: Claude writes and labels caller lines for each moment of a call. These pin the parts
that don't need Claude: which acts each moment asks for, parsing its reply, and keeping eval lines out."""
from lab.understand.acts import ACTS
from lab.understand.teacher_claude import CONTEXTS, cells, parse, prompt


def test_every_context_has_her_line_and_known_acts():
    for name, c in CONTEXTS.items():
        assert c["she_said"].strip() and c["acts"]
        assert set(c["acts"]) <= set(ACTS), name


def test_cells_cover_every_act_somewhere():
    assert {a for _, a in cells()} == set(ACTS)


def test_prompt_names_the_moment_and_the_act():
    p = prompt("confirm", "affirm", n=30, seed=3)
    assert CONTEXTS["confirm"]["she_said"] in p and ACTS["affirm"] in p and "30" in p


def test_parse_keeps_valid_rows_and_drops_junk():
    out = 'Here you go:\n```json\n[{"text": "yeah do it", "slots": {}}, {"text": "it\'s Mike", "slots": {"name": "Mike"}},' \
          ' {"text": "", "slots": {}}, {"text": "x", "slots": {"colour": "red"}}, "junk"]\n```'
    rows = parse(out, "name_check", "correct_name", banned={"yeah do it"})
    assert [r["text"] for r in rows] == ["it's Mike"]
    assert rows[0] == {"asked": "name_check", "she_said": CONTEXTS["name_check"]["she_said"], "text": "it's Mike",
                       "act": "correct_name", "slots": {"name": "Mike"}, "source": "claude-s1"}


def test_parse_survives_no_json():
    assert parse("I can't help with that.", "open", "book", banned=set()) == []


def test_second_annotator_keeps_agreeing_rows_with_the_ordered_acts():
    from lab.understand.audit import merge, parse_labels
    row = {"text": "Yep, that's right. Thanks, bye!", "act": "affirm"}
    assert merge(row, ["affirm", "goodbye"]) == {**row, "acts": ["affirm", "goodbye"]}
    assert merge(row, ["goodbye"]) is None and merge(row, None) is None
    assert parse_labels('[["affirm"], ["nonsense"], ["goodbye","affirm"]]', 3) == [["affirm"], None, ["goodbye", "affirm"]]
    assert parse_labels('[["affirm"]]', 2) == [None, None]
