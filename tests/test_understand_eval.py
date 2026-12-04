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
