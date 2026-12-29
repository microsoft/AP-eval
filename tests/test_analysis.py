import json

import pandas as pd
import pytest

from results_analysis import analyze_run, extract_answer, is_correct, latest_records, normalized_accuracy_table


def record(id_, error=None, content='{"min": 1}', **extra):
    base = {"id": id_, "problem": "Min", "data_type": "integer", "n": 5, "trial": 0, "expected_output": "1"}
    return {**base, "error": error, "content": None if error else content, **extra}


@pytest.mark.parametrize("content, expected", [
    ('{"min": 1}', 1),
    ('```json\n{"min": -2}\n```', -2),
    ('{"other": 1}', None),
    ("not json", None),
    ("[1]", None),
    (None, None),
])
def test_extract_answer(content, expected):
    assert extract_answer("Min", {"content": content}) == expected


@pytest.mark.parametrize("problem, content, expected", [
    ("Majority1", '{"majority_1s": true}', True),
    ("Majority1", '{"majority_1s": True}', True),
    ("Majority1", "```json\n{'majority_1s': False}\n```", False),
    ("OneHopInduction", '{"onehop": "None"}', "None"),
    ("OneHopInduction", "{'onehop': 'None'}", "None"),
    ("Majority1", "{majority_1s: True}", None),
])
def test_extract_answer_accepts_python_literals(problem, content, expected):
    assert extract_answer(problem, {"content": content}) == expected


def test_records_without_raw_responses_use_stored_answer():
    assert extract_answer("Min", {"answer": "7", "content": None}) == "7"


@pytest.mark.parametrize("problem, data_type, answer, expected, correct", [
    ("Min", "integer", 2, "2", True),
    ("Min", "integer", "2.0", "2", True),
    ("Min", "integer", None, "2", False),
    ("Majority1", "integer", True, "True", True),
    ("Majority1", "integer", "yes", "True", True),
    ("Majority1", "integer", False, "True", False),
    ("Index", "string", "Apple", "apple", False),
    ("Index", "string", '"apple"', "apple", True),
    ("Index", "string", "'apple'", "apple", True),
    ("Index", "string", "'apple", "apple", False),
    ("Index", "integer", '"7"', "7", True),
    ("Index", "integer_tuple", "(1,2)", "(1, 2)", True),
    ("Index", "integer_tuple", "[1, 2]", "(1, 2)", True),
    ("Index", "integer_tuple", '"(1, 2)"', "(1, 2)", True),
    ("Index", "integer_tuple", "(2, 1)", "(1, 2)", False),
    ("Index", "integer_tuple", "(1, 2, 3)", "(1, 2)", False),
    ("Index", "string_tuple", '("a", "b")', "('a', 'b')", True),
    ("Index", "string_tuple", "(a, b)", "('a', 'b')", True),
    ("Index", "string_tuple", "['a', 'b']", "('a', 'b')", True),
    ("Index", "string_tuple", "'a', 'b'", "('a', 'b')", True),
    ("Index", "string_tuple", "(b, a)", "('a', 'b')", False),
    ("Index", "string_tuple", "(a b)", "('a', 'b')", False),
    ("OneHopInduction", "integer", '"None"', "None", True),
])
def test_is_correct(problem, data_type, answer, expected, correct):
    assert is_correct(problem, data_type, answer, expected) is correct


def test_latest_success_wins_over_failures():
    chosen = latest_records([
        record("a", error={"type": "X"}), record("a", content='{"min": 2}'), record("a", error={"type": "Y"}),
        record("b", error={"type": "X"}), record("b", error={"type": "Z"}),
        record("c", content='{"min": 3}'), record("c", content='{"min": 4}'),
    ])
    by_id = {r["id"]: r for r in chosen}
    assert by_id["a"]["content"] == '{"min": 2}'
    assert by_id["b"]["error"] == {"type": "Z"}
    assert by_id["c"]["content"] == '{"min": 4}'


def test_analyze_run_excludes_api_errors_from_accuracy(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    usage = {"completion_tokens_details": {"reasoning_tokens": 10}}
    answer_only = record("Min/integer/n=5/trial=4", usage=usage)
    del answer_only["content"]
    answer_only["answer"] = 1
    records = [
        record("Min/integer/n=5/trial=0", usage=usage),
        record("Min/integer/n=5/trial=1", content='{"min": 0}', usage=usage),
        record("Min/integer/n=5/trial=2", content="garbled", usage=usage),
        record("Min/integer/n=5/trial=3", error={"type": "Timeout", "message": "t"}),
        answer_only,
    ]
    (run_dir / "Min.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    summary = analyze_run(run_dir, plots=True)
    row = summary.iloc[0]
    assert (row["examples"], row["api_errors"], row["scored"]) == (5, 1, 4)
    assert row["accuracy"] == pytest.approx(2 / 4)
    assert row["mean_reasoning_tokens"] == 10
    assert (run_dir / "plots" / "Min_integer.png").exists()
    assert len(pd.read_csv(run_dir / "scores.csv")) == 5


def test_normalized_accuracy_table_ranks_models_by_mean_over_n(tmp_path):
    # Parity is True/False (K = 2): normalized = 2 * accuracy - 1, floored at 0.
    rows = [("A", 5, 1.0), ("A", 10, 0.5), ("B", 5, 0.9), ("B", 10, 0.9)]
    path = tmp_path / "summary_all.csv"
    pd.DataFrame(
        [{"model": m, "problem": "Parity", "data_type": "integer", "n": n, "accuracy": a} for m, n, a in rows]
    ).to_csv(path, index=False)
    assert normalized_accuracy_table(path).splitlines() == [
        "| Rank | Model | Normalized accuracy |",
        "|---:|---|---:|",
        "| 1 | B | 80.0% |",
        "| 2 | A | 50.0% |",
    ]
