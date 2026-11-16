"""Shared problem registry, datatypes, example IDs, and answer normalization."""

import ast
import importlib
import json
import re
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Dict, List


class DataType(str, Enum):
    INTEGER = "integer"
    STRING = "string"
    INTEGER_TUPLE = "integer_tuple"
    STRING_TUPLE = "string_tuple"


# Columns returned by every experiment generator.
DATA_COLUMNS = ("data", "data_type", "expected_output", "n", "trial")

_PROBLEM_REGISTRY = None
_BOOL_TRUE = {"true", "yes", "1"}
_BOOL_FALSE = {"false", "no", "0"}

_PROBLEM_MODULES = {
    "AllDuplicates": "experiment_all_duplicates",
    "AllUnique": "experiment_all_unique",
    "ArgMin": "experiment_argmin",
    "BinaryAddition": "experiment_binary_addition",
    "BinaryAnd": "experiment_binary_and",
    "BooleanFormulaValue": "experiment_boolean_formula_value",
    "DAGReachability": "experiment_dag_reachability",
    "DictLookup": "experiment_dict_lookup",
    "Dyck1": "experiment_dyck1",
    "Dyck2": "experiment_dyck2",
    "Equality": "experiment_equality",
    "FindUnique": "experiment_find_unique",
    "ForestDegreeAbove1": "experiment_forest_degree_above1",
    "ForestIsolatedNode": "experiment_forest_isolated_node",
    "HammingDistance": "experiment_hamming_distance",
    "Index": "experiment_index",
    "LargestDiff": "experiment_largest_diff",
    "LongestIncreasingSubsequence": "experiment_longest_increasing_subsequence",
    "Majority1": "experiment_majority1",
    "Match2": "experiment_match2",
    "Match3": "experiment_match3",
    "Min": "experiment_min",
    "OneHopInduction": "experiment_1hop_induction",
    "Parity": "experiment_parity",
    "S5Word": "experiment_s5_word",
    "SetDisjoint": "experiment_set_disjoint",
    "SortNext": "experiment_sort_next",
    "SortedList": "experiment_sorted_list",
    "SortedListDominance": "experiment_sorted_list_dominance",
    "SubSequence": "experiment_sub_sequence",
    "TargetInList": "experiment_target_in_list",
    "TwoHopInduction": "experiment_2hop_induction",
    "UniqueMode": "experiment_unique_mode",
    "UnsortedListDominance": "experiment_unsorted_list_dominance",
}


def get_problem_registry() -> Dict[str, Any]:
    """Lazily instantiate and return all problems, keyed by name.

    Problem ``X`` is the class ``XProblem`` in ``experiments/<module>.py``.
    """
    global _PROBLEM_REGISTRY
    if _PROBLEM_REGISTRY is None:
        _PROBLEM_REGISTRY = {}
        for name, module in _PROBLEM_MODULES.items():
            problem = getattr(importlib.import_module(f"experiments.{module}"), f"{name}Problem")()
            assert problem.name == name, f"{module}: {problem.name} != {name}"
            _PROBLEM_REGISTRY[name] = problem
    return _PROBLEM_REGISTRY


def get_problem(problem_name: str) -> Any:
    """Return a registered problem or raise ValueError."""
    problem = get_problem_registry().get(problem_name)
    if problem is None:
        raise ValueError(f"Unknown problem: {problem_name}")
    return problem


def get_supported_data_types(problem_name: str) -> List[DataType]:
    """Return the datatypes a problem supports, in canonical order."""
    supported = get_problem(problem_name).data_types
    return [data_type for data_type in DataType if data_type in supported]


def answer_field(problem_name: str) -> str:
    """Return the single field name of a problem's structured response."""
    return get_problem(problem_name).answer_field


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_LITERAL_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError)


def _load_object(text: str) -> Any:
    """Parse JSON, falling back to a Python literal such as {"x": True}; None if neither parses."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(text)
    except _LITERAL_ERRORS:
        return None


def parse_answer(problem_name: str, content: Any) -> Any:
    """Return the answer field from a JSON response text, or None if absent.

    The JSON object may be surrounded by other text (e.g. a code fence), and
    Python-style literals (True, False, None, single quotes) are accepted, since
    they cannot change the answer's meaning.
    """
    if not isinstance(content, str):
        return None
    parsed = _load_object(content)
    if parsed is None and (match := _JSON_OBJECT.search(content)):
        parsed = _load_object(match.group(0))
    if not isinstance(parsed, dict):
        return None
    return parsed.get(answer_field(problem_name))


def extract_answer(problem_name: str, record: Dict[str, Any]) -> Any:
    """Return a result record's answer.

    Records saved without raw responses store
    the extracted ``answer``; otherwise it is parsed from ``content``.
    """
    if "answer" in record:
        return record["answer"]
    return parse_answer(problem_name, record.get("content"))


def is_boolean_problem(problem_name: str) -> bool:
    """Return whether a problem's answer is a Boolean."""
    return get_problem(problem_name).is_boolean


def rows_per_trial(problem_name: str) -> int:
    """Boolean problems emit one True and one False row per trial."""
    return 2 if is_boolean_problem(problem_name) else 1


def example_id(problem_name: str, data_type: str, n: int, trial: int, label: object = None) -> str:
    """Return a stable, human-readable ID for one generated example.

    Boolean problems have two examples per trial, distinguished by their label.
    """
    base = f"{problem_name}/{data_type}/n={int(n)}/trial={int(trial)}"
    return base if label is None else f"{base}/{str(label).lower()}"


def normalize_output(value: object) -> str:
    """Normalize Boolean-like and numeric values for comparison."""
    s = str(value).strip().lower()
    if s in _BOOL_TRUE:
        return "1"
    if s in _BOOL_FALSE:
        return "0"
    try:
        number = Decimal(s)
    except InvalidOperation:
        return s
    if not number.is_finite():
        return s
    if number == 0:
        return "0"
    return format(number.normalize(), "f")


def _unquote(text: str) -> str:
    """Strip whitespace and one layer of matching surrounding quotes."""
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1].strip()
    return text


def _parse_pair(text: str, item_type: type) -> tuple | None:
    """Parse a two-item answer written as a tuple or list, e.g. (3, 7) or [3, 7].

    String items may be unquoted, e.g. (apple, pear): generated strings are
    lowercase letters only, so this reading is unambiguous.
    """
    try:
        value = ast.literal_eval(text)
    except _LITERAL_ERRORS:
        value = [item.strip(" '\"") for item in text.strip("()[] ").split(",")] if item_type is str else None
    if isinstance(value, (tuple, list)) and len(value) == 2 and all(type(item) is item_type for item in value):
        return tuple(value)
    return None


def normalize_answer(problem_name: str, value: object, data_type: str = "integer") -> str:
    """Normalize an answer for comparison, ignoring formatting that cannot change its meaning.

    Surrounding quotes are dropped, numbers compare by value, and pairs compare
    by their items whether written as a tuple or a list, with or without quotes
    around string items. String content and case are compared exactly.
    """
    if is_boolean_problem(problem_name):
        return normalize_output(value)
    dtype = DataType(data_type)
    text = str(value).strip()
    if dtype in {DataType.INTEGER_TUPLE, DataType.STRING_TUPLE}:
        item_type = int if dtype is DataType.INTEGER_TUPLE else str
        pair = _parse_pair(text, item_type) or _parse_pair(_unquote(text), item_type)
        return _unquote(text) if pair is None else repr(pair)
    text = _unquote(text)
    if dtype is DataType.STRING:
        return text
    try:
        number = Decimal(text)
    except InvalidOperation:
        return text
    if not number.is_finite():
        return text
    return "0" if number == 0 else format(number.normalize(), "f")
