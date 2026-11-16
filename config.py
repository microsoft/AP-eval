"""Load and validate the benchmark configuration file.

A configuration has one ``data`` section describing the generated examples and a
list of ``runs``. Each run evaluates one model configuration on some or all of
the generated examples and writes its results to ``results/<name>/``.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from utils import DataType, get_problem_registry

MIN_N = 5
DATA_KEYS = {"seed", "problems", "data_types", "ns", "examples"}
RUN_KEYS = {
    "name", "model", "params", "hook", "hook_options",
    "problems", "data_types", "ns", "examples",
    "max_concurrency", "num_retries", "timeout", "rpm", "save_responses",
}
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_unknown(section: Dict[str, Any], allowed: set, where: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown field(s) {unknown}")


def _validate_data(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("'data' must be an object")
    _check_unknown(data, DATA_KEYS, "data")
    for field in ("problems", "data_types", "ns", "examples"):
        if field not in data:
            raise ValueError(f"data: missing required field '{field}'")

    registry = get_problem_registry()
    problems = list(registry) if data["problems"] == "all" else data["problems"]
    if not isinstance(problems, list) or not problems:
        raise ValueError("data.problems must be \"all\" or a nonempty list")
    unknown = [p for p in problems if p not in registry]
    if unknown:
        raise ValueError(f"data.problems: unknown problem(s) {unknown}")

    data_types = data["data_types"]
    if not isinstance(data_types, list) or not data_types:
        raise ValueError("data.data_types must be a nonempty list")
    for value in data_types:
        DataType(value)

    ns = data["ns"]
    if not isinstance(ns, list) or not ns or not all(_is_int(n) and n >= MIN_N for n in ns):
        raise ValueError(f"data.ns must be a nonempty list of integers >= {MIN_N}")

    examples = data["examples"]
    if not _is_int(examples) or examples < 1:
        raise ValueError("data.examples must be an integer >= 1")

    seed = data.get("seed", 0)
    if not _is_int(seed):
        raise ValueError("data.seed must be an integer")

    return {
        "seed": seed,
        "problems": list(dict.fromkeys(problems)),
        "data_types": list(dict.fromkeys(data_types)),
        "ns": list(dict.fromkeys(ns)),
        "examples": examples,
    }


def _subset(run: Dict[str, Any], field: str, data: Dict[str, Any], where: str) -> List[Any]:
    values = run.get(field, data[field])
    if values == "all" and field == "problems":
        values = data[field]
    if not isinstance(values, list) or not values:
        raise ValueError(f"{where}.{field} must be a nonempty list")
    outside = [v for v in values if v not in data[field]]
    if outside:
        raise ValueError(f"{where}.{field}: {outside} not in the data section")
    return list(dict.fromkeys(values))


def _validate_run(run: Dict[str, Any], data: Dict[str, Any], index: int) -> Dict[str, Any]:
    where = f"runs[{index}]"
    if not isinstance(run, dict):
        raise ValueError(f"{where} must be an object")
    _check_unknown(run, RUN_KEYS, where)
    name = run.get("name")
    if not isinstance(name, str) or not _RUN_NAME.match(name):
        raise ValueError(f"{where}.name must be a nonempty name of letters, digits, '.', '_' or '-'")
    if not isinstance(run.get("model"), str) or not run["model"].strip():
        raise ValueError(f"{where}.model must be a nonempty string")
    for field in ("params", "hook_options"):
        if not isinstance(run.get(field, {}), dict):
            raise ValueError(f"{where}.{field} must be an object")
    hook = run.get("hook")
    if hook is not None and (not isinstance(hook, str) or not hook.strip()):
        raise ValueError(f"{where}.hook must be a module name")

    examples = run.get("examples", data["examples"])
    if not _is_int(examples) or not 1 <= examples <= data["examples"]:
        raise ValueError(f"{where}.examples must be an integer between 1 and data.examples")
    max_concurrency = run.get("max_concurrency", 8)
    num_retries = run.get("num_retries", 3)
    timeout = run.get("timeout", 600)
    rpm = run.get("rpm")
    save_responses = run.get("save_responses", True)
    if not isinstance(save_responses, bool):
        raise ValueError(f"{where}.save_responses must be true or false")
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise ValueError(f"{where}.max_concurrency must be an integer >= 1")
    if not _is_int(num_retries) or num_retries < 0:
        raise ValueError(f"{where}.num_retries must be an integer >= 0")
    if not _is_number(timeout) or timeout <= 0:
        raise ValueError(f"{where}.timeout must be a positive number of seconds")
    if rpm is not None and (not _is_number(rpm) or rpm <= 0):
        raise ValueError(f"{where}.rpm must be a positive number or omitted")

    return {
        "name": name,
        "model": run["model"],
        "params": run.get("params", {}),
        "hook": hook,
        "hook_options": run.get("hook_options", {}),
        "problems": _subset(run, "problems", data, where),
        "data_types": _subset(run, "data_types", data, where),
        "ns": _subset(run, "ns", data, where),
        "examples": examples,
        "max_concurrency": max_concurrency,
        "num_retries": num_retries,
        "timeout": timeout,
        "rpm": rpm,
        "save_responses": save_responses,
    }


def load_config(path: str | Path) -> Dict[str, Any]:
    """Return the validated configuration with defaults filled in."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")
    _check_unknown(raw, {"data", "runs"}, "config")
    if "data" not in raw:
        raise ValueError("config: missing 'data' section")
    data = _validate_data(raw["data"])
    runs = raw.get("runs", [])
    if not isinstance(runs, list):
        raise ValueError("'runs' must be a list")
    runs = [_validate_run(run, data, i) for i, run in enumerate(runs)]
    names = [run["name"] for run in runs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate run names: {duplicates}")
    return {"data": data, "runs": runs}
