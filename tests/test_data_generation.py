import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

import data_generation
from conftest import SMALL_DATA, write_config
from example_prompts import typed_answer
from results_analysis import extract_answer, is_correct
from utils import (
    DataType,
    answer_field,
    get_problem,
    get_problem_registry,
    get_supported_data_types,
    is_boolean_problem,
    normalize_answer,
    rows_per_trial,
)

ALL_TYPES = [dtype.value for dtype in DataType]
NS = [5, 12]
EXAMPLES = 4
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def generated():
    return {name: data_generation.generate_problem_data(name, ALL_TYPES, NS, EXAMPLES) for name in get_problem_registry()}


@pytest.mark.parametrize("problem_name", list(get_problem_registry()))
def test_problem_generates_complete_examples(generated, problem_name):
    frame = generated[problem_name]
    supported = get_supported_data_types(problem_name)
    trials = EXAMPLES // rows_per_trial(problem_name)
    assert list(frame.columns) == ["id", "data", "data_type", "expected_output", "n", "trial"]
    assert len(frame) == len(supported) * len(NS) * trials * rows_per_trial(problem_name)
    assert frame["id"].is_unique
    assert set(frame["data_type"]) == {dtype.value for dtype in supported}
    assert all(isinstance(value, str) for value in frame["expected_output"])
    if is_boolean_problem(problem_name):
        assert set(frame["expected_output"]) == {"True", "False"}


@pytest.mark.parametrize("problem_name", list(get_problem_registry()))
def test_problem_declares_its_own_settings(problem_name):
    """Each problem's class states these itself rather than inheriting them."""
    own = vars(type(get_problem(problem_name)))
    assert {"name", "response_format", "data_types", "__doc__"} <= set(own)
    assert own["__doc__"], "the docstring's first line summarizes the problem in example_prompts.md"


@pytest.mark.parametrize("problem_name", list(get_problem_registry()))
def test_prompts_render_and_correct_answers_score_correct(generated, problem_name):
    problem = get_problem(problem_name)
    for row in generated[problem_name].itertuples():
        prompt = problem.get_prompt(row.data_type).format(data=row.data)
        assert row.data in prompt
        content = json.dumps({answer_field(problem_name): typed_answer(problem_name, row.expected_output)})
        answer = extract_answer(problem_name, {"content": content})
        assert is_correct(problem_name, row.data_type, answer, row.expected_output), row.id


TEXT_ANSWER_PROBLEMS = [
    name for name, problem in get_problem_registry().items()
    if problem.response_format.model_fields[problem.answer_field].annotation is str
]


@pytest.mark.parametrize("problem_name", TEXT_ANSWER_PROBLEMS)
def test_text_answers_show_a_json_example_in_canonical_form(problem_name):
    problem = get_problem(problem_name)
    for data_type in problem.data_types:
        prompt = problem.get_prompt(data_type).format(data="")
        example = json.loads(re.search(r"For example: (\{.*\})$", prompt, re.M).group(1))
        value = example[problem.answer_field]
        # The example is written exactly as expected answers are stored.
        assert normalize_answer(problem_name, value, data_type.value) == value


def test_groups_do_not_depend_on_other_requested_groups():
    alone = data_generation.generate_problem_data("SortNext", ["string"], [5], 4)
    together = data_generation.generate_problem_data("SortNext", ["integer", "string"], [10, 5], 4)
    pd.testing.assert_frame_equal(alone, together[together["id"].isin(alone["id"])].reset_index(drop=True))


@pytest.mark.parametrize("n", [5, 12, 1000])
@pytest.mark.parametrize("problem_name", list(get_problem_registry()))
def test_possible_answer_counts(problem_name, n):
    problem = get_problem(problem_name)
    for dtype in problem.data_types:
        if problem.is_boolean:
            expected = 2
        elif problem_name in ("Min", "ArgMin", "LongestIncreasingSubsequence"):
            expected = n
        elif problem_name == "HammingDistance":
            expected = n + 1
        elif problem_name == "LargestDiff":
            expected = 2 * n + 1
        elif problem_name in ("OneHopInduction", "TwoHopInduction"):
            expected = 11
        elif problem_name in ("DictLookup", "FindUnique", "Index", "SortNext"):
            scalar = 2 * n + 1 if dtype.value.startswith("integer") else 12_356_630
            expected = scalar ** 2 if dtype.value.endswith("_tuple") else scalar
        else:
            pytest.fail(f"Missing answer-count expectation for {problem_name}")
        assert problem.possible_answer_count(n, dtype) == expected
        assert problem.possible_answer_count(n, dtype.value) == expected


@pytest.mark.parametrize("n", [0, -1, 4, 5.5, True, "5", None])
def test_possible_answer_count_rejects_invalid_size(n):
    with pytest.raises(ValueError, match="n must be an integer >= 5"):
        get_problem("ArgMin").possible_answer_count(n, "integer")


@pytest.mark.parametrize("data_type", ["string", "invalid"])
def test_possible_answer_count_rejects_unsupported_datatype(data_type):
    with pytest.raises(ValueError):
        get_problem("Min").possible_answer_count(5, data_type)


def test_possible_answer_counts_follow_generator_settings():
    class NarrowIndex(get_problem("Index").__class__):
        def int_range(self, n):
            return 100, 100 + n

    class SmallAlphabet(get_problem("TwoHopInduction").__class__):
        alphabet_size = 6

    assert NarrowIndex().possible_answer_count(5, "integer") == 6
    assert NarrowIndex().possible_answer_count(5, "integer_tuple") == 36
    assert SmallAlphabet().possible_answer_count(5, "integer") == 7


def test_non_boolean_answer_count_must_be_explicit():
    from experiments.experiment_base import BaseProblem

    class Uncounted(get_problem("Index").__class__):
        _possible_answer_count = BaseProblem._possible_answer_count

    with pytest.raises(NotImplementedError, match="must define its possible answer count"):
        Uncounted().possible_answer_count(5, "integer")


def test_seed_changes_examples():
    first = data_generation.generate_problem_data("Min", ["integer"], [25], 3, seed=0)
    second = data_generation.generate_problem_data("Min", ["integer"], [25], 3, seed=1)
    assert list(first["id"]) == list(second["id"])
    assert list(first["data"]) != list(second["data"])


def _field(data: str, name: str):
    return ast.literal_eval(re.search(rf"^{name}: (.*)$", data, re.M).group(1))


def test_subsequence_negatives_differ_from_positives_only_in_order():
    frame = data_generation.generate_problem_data("SubSequence", ["integer", "string"], [5, 50], 20)
    for _, pair in frame.groupby(["data_type", "n", "trial"]):
        positive, negative = (pair.loc[pair["expected_output"] == label, "data"].item() for label in ("True", "False"))
        assert _field(positive, "List B") == _field(negative, "List B")
        assert Counter(_field(positive, "List A")) == Counter(_field(negative, "List A"))


def test_match3_integer_positives_have_exactly_one_matching_pair():
    frame = data_generation.generate_problem_data("Match3", ["integer"], [5, 10, 100], 20)
    for row in frame[frame["expected_output"] == "True"].itertuples():
        values, x = _field(row.data, "List"), _field(row.data, "X")
        pairs = sum(values[i] + values[j] + x == 0 for i in range(len(values)) for j in range(i + 1, len(values)))
        assert pairs == 1, row.id


def test_sort_next_answer_is_not_mostly_the_last_prefix_item():
    frame = data_generation.generate_problem_data("SortNext", ALL_TYPES, [10, 100], 50)
    repeats = [str(_field(row.data, "Sorted prefix")[-1]) == row.expected_output for row in frame.itertuples()]
    assert 0.4 < sum(repeats) / len(repeats) < 0.6


def test_min_answers_are_spread_out():
    frame = data_generation.generate_problem_data("Min", ["integer"], [100], 50)
    assert Counter(frame["expected_output"]).most_common(1)[0][1] <= 5


@pytest.mark.parametrize("problem_name", ["Min", "ArgMin"])
def test_min_and_argmin_lists_are_positive(problem_name):
    frame = data_generation.generate_problem_data(problem_name, ["integer"], [5, 100], 20)
    assert all(min(_field(data, "List")) >= 1 for data in frame["data"])


@pytest.mark.parametrize("problem_name", ["OneHopInduction", "TwoHopInduction"])
def test_hop_induction_planted_structure(problem_name):
    """Fixed None rate, answers spread over the whole list, decoys that grow with n,
    and no decoy followed by the correct next item."""
    problem = get_problem(problem_name)
    frame = data_generation.generate_problem_data(problem_name, ["integer"], [5, 200], 50)
    for n, group in frame.groupby("n"):
        assert (group["expected_output"] == "None").sum() == 10
        depths, decoys = [], []
        for data in group["data"]:
            values, position = _field(data, "List"), n - 1
            assert set(values) <= set(range(problem.alphabet_size))
            for _ in range(problem.hops):
                earlier = [i for i in range(position) if values[i] == values[position]]
                if not earlier:
                    break
                following = values[earlier[-1] + 1]
                assert all(values[j + 1] != following for j in earlier[:-1]), data
                decoys.append(len(earlier) - 1)
                position = earlier[-1] + 1
            else:
                depths.append((n - position) / n)
        if n == 200:
            assert min(depths) < 0.1 and max(depths) > 0.9
            assert sum(decoys) / len(decoys) > 5


def test_overriding_a_random_value_default_changes_lists_built_from_it():
    class NarrowRange(get_problem("Equality").__class__):
        def int_range(self, n):
            return 100, 100 + n

    problem = NarrowRange()
    values = problem.random_list("integer", 50, 5) + problem.distinct_elements("integer", 6, 5)
    values += [x for pair in problem.random_list("integer_tuple", 20, 5) for x in pair]
    assert all(100 <= x <= 105 for x in values)


def _pairs(frame):
    """Yield (True example data, False example data) for each trial."""
    for _, pair in frame.groupby(["data_type", "n", "trial"]):
        yield tuple(pair.loc[pair["expected_output"] == label, "data"].item() for label in ("True", "False"))


def test_boolean_formula_labels_and_pairs():
    frame = data_generation.generate_problem_data("BooleanFormulaValue", ["integer"], [5, 50, 200], 20)
    for row in frame.itertuples():
        formula = row.data.removeprefix("Formula: ")
        assert formula.count("1") + formula.count("0") == row.n
        python = formula.replace("AND", "and").replace("OR", "or").replace("NOT", "not")
        assert str(bool(eval(python))) == row.expected_output, row.id
    for positive, negative in _pairs(frame):
        differences = [(a, b) for a, b in zip(positive, negative) if a != b]
        assert len(positive) == len(negative) and len(differences) == 1 and set(differences[0]) == {"0", "1"}


def test_s5_word_labels_and_pairs():
    def compose(perms):
        images = [1, 2, 3, 4, 5]
        for perm in perms:
            images = [perm[x - 1] for x in images]
        return images

    def is_even(perm):
        return sum(perm[i] > perm[j] for i in range(5) for j in range(i + 1, 5)) % 2 == 0

    frame = data_generation.generate_problem_data("S5Word", ["integer"], [5, 50, 200], 20)
    for row in frame.itertuples():
        perms = _field(row.data, "Permutations")
        assert len(perms) == row.n and all(sorted(p) == [1, 2, 3, 4, 5] for p in perms)
        product = compose(perms)
        assert str(product == [1, 2, 3, 4, 5]) == row.expected_output, row.id
        assert is_even(product)  # so the parities of the permutations don't reveal the answer
    for positive, negative in _pairs(frame):
        positive, negative = _field(positive, "Permutations"), _field(negative, "Permutations")
        assert sum(p != q for p, q in zip(positive, negative)) == 1


def test_generation_is_reproducible_across_hash_seeds():
    script = (
        "import hashlib, data_generation, utils;"
        "h = hashlib.sha256();"
        "[h.update(data_generation.generate_problem_data(p, ['string', 'string_tuple'], [5, 10], 4).to_json().encode())"
        " for p in utils.get_problem_registry() if utils.DataType.STRING in utils.get_supported_data_types(p)];"
        "print(h.hexdigest())"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", script], cwd=REPO, check=True, capture_output=True, text=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    }
    assert len(digests) == 1


def test_main_writes_one_jsonl_per_problem(tmp_path):
    config = write_config(tmp_path, SMALL_DATA, [])
    assert data_generation.main(str(config), str(tmp_path / "data")) == 0
    written = sorted(path.name for path in (tmp_path / "data").iterdir())
    assert written == ["Majority1.jsonl", "Min.jsonl", "manifest.json"]
    frame = data_generation.read_examples(tmp_path / "data" / "Majority1.jsonl")
    assert frame["id"].tolist()[:2] == ["Majority1/integer/n=5/trial=0/true", "Majority1/integer/n=5/trial=0/false"]


def test_manifest_records_settings_and_hash_per_problem(tmp_path):
    data_dir = tmp_path / "data"
    assert data_generation.main(str(write_config(tmp_path, SMALL_DATA, [])), str(data_dir)) == 0
    manifest = data_generation.read_manifest(data_dir)
    assert manifest["Min"] == {
        "seed": 0, "data_types": ["integer"], "ns": [5, 10], "examples": 2,
        "sha256": data_generation.file_sha256(data_dir / "Min.jsonl"),
    }
    # Regenerating one problem updates its entry and keeps the others.
    other = write_config(tmp_path, {**SMALL_DATA, "problems": ["Min"], "seed": 7}, [])
    assert data_generation.main(str(other), str(data_dir)) == 0
    updated = data_generation.read_manifest(data_dir)
    assert updated["Min"]["seed"] == 7 and updated["Majority1"] == manifest["Majority1"]


@pytest.mark.parametrize("problem_name", ["Min", "Majority1", "DictLookup", "SortNext"])
def test_examples_round_trip_through_jsonl(tmp_path, problem_name):
    frame = data_generation.generate_problem_data(problem_name, ALL_TYPES, [5], 4)
    path = tmp_path / "examples.jsonl"
    data_generation.write_examples(frame, path)
    loaded = data_generation.read_examples(path)
    pd.testing.assert_frame_equal(loaded, frame.reset_index(drop=True))
    assert all(isinstance(value, str) for value in loaded["expected_output"])
