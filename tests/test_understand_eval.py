"""The Understander yardstick (plan S0): lab/understand/eval.jsonl rows are well formed, and the
brain scorer replays each one end to end and reports a pass rate split by tuned vs fresh rows."""
import json
from pathlib import Path

from lab.understand.acts import ACTS, SLOTS, asked
from lab.understand.score_brain import EXPECT_KEYS, check, load_rows, score

ROOT = Path(__file__).resolve().parents[1]
ROWS = load_rows(ROOT / "lab" / "understand" / "eval.jsonl")


def test_rows_are_well_formed():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)) and len(ROWS) >= 60
    for r in ROWS:
        assert r["act"] in ACTS, r["id"]
        assert r["source"] in ("simcall-replay", "fresh"), r["id"]
        assert isinstance(r["context"], list) and r["heard"].strip()
        assert set(r["expect"]) <= EXPECT_KEYS and r["expect"], r["id"]
        assert set(r.get("slots", {})) <= set(SLOTS), r["id"]


def test_eval_text_never_appears_in_intent_training_data():
    training = {json.loads(l)["text"].lower().strip() for l in open(ROOT / "lab" / "intents" / "sim_rounds.jsonl", encoding="utf-8") if l.strip()}
    fresh = [r for r in ROWS if r["source"] == "fresh"]
    assert not [r["id"] for r in fresh if r["heard"].lower().strip() in training]


def test_asked_groups_her_last_action():
    assert asked("confirm_required") == "confirm" and asked("ask_code") == "code" and asked(None) == "open"


def test_check_reports_what_failed():
    from types import SimpleNamespace
    r = SimpleNamespace(action="unknown", speech="Sorry?")
    assert check({"action_in": ["booked"]}, r, booked=0, name=None, message=None) == ["action unknown not in ['booked']"]
    assert check({"says_any": ["sorry"], "booked": 0}, r, booked=0, name=None, message=None) == []


def test_score_replays_every_row_and_splits_tuned_from_fresh():
    rep = score(ROWS)
    assert rep["n"] == len(ROWS)
    assert set(rep["by_source"]) == {"simcall-replay", "fresh"}
    assert all(f["id"] for f in rep["failures"])
    assert 0 <= rep["pass_rate"] <= 1


def test_asked_from_reads_her_words_when_one_action_covers_two_questions():
    from lab.understand.acts import asked_from
    assert asked_from("name_taken", "Thanks! I have your name as Dave. Did I get that right?") == "name_check"
    assert asked_from("name_taken", "Great, thanks Dave! Is there anything else I can help with?") == "anything_else"
    assert asked_from(None, None) == "open"


def test_context_rows_carry_what_she_last_said():
    from lab.understand.score_brain import context_rows
    rows = context_rows([r for r in ROWS if r["id"] in ("cf01", "nc01", "op02")])
    by = {r["id"]: r for r in rows}
    assert by["cf01"]["asked"] == "confirm" and "book it" in by["cf01"]["she_said"].lower()
    assert by["nc01"]["asked"] == "name_check"
    assert by["op02"]["asked"] == "open" and by["op02"]["she_said"]
