"""Generate benchmark examples into ``data/<problem>.jsonl``.

Each line is one example: ``id``, ``data``, ``data_type``, ``expected_output``
(always a string), ``n``, and ``trial``.

Each (problem, datatype, n) group is generated from its own seed, derived from
the configured base seed, so results do not depend on which other groups are
generated. ``examples`` is the number of examples per group. Boolean problems
use ``examples // 2`` trials, each with one True and one False example.

``data/manifest.json`` records, per problem file, the settings it was generated
with and its SHA-256, so ``run_experiments.py`` can reject stale data and record
exactly which data a run used.

Usage: python data_generation.py [--config config.json] [--data-dir data]
"""

import argparse
import hashlib
import json
import logging
import os
import random
from pathlib import Path

import pandas as pd

from config import load_config
from utils import (
    DATA_COLUMNS,
    example_id,
    get_problem,
    get_supported_data_types,
    is_boolean_problem,
    rows_per_trial,
)

logger = logging.getLogger("apeval.data_generation")

EXAMPLE_COLUMNS = ["id", *DATA_COLUMNS]
MANIFEST_NAME = "manifest.json"


def group_seed(seed: int, problem_name: str, data_type: str, n: int) -> int:
    """Derive a stable per-group seed (independent of PYTHONHASHSEED)."""
    digest = hashlib.sha256(f"{seed}/{problem_name}/{data_type}/{n}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _validate_group(problem_name: str, frame: pd.DataFrame, data_type: str, n: int, trials: int) -> None:
    where = f"{problem_name}/{data_type}/n={n}"
    if list(frame.columns) != list(DATA_COLUMNS):
        raise ValueError(f"{where}: generator returned columns {list(frame.columns)}")
    if frame[list(DATA_COLUMNS)].isna().any().any():
        raise ValueError(f"{where}: generator returned missing values")
    if set(frame["data_type"]) != {data_type} or set(frame["n"]) != {n}:
        raise ValueError(f"{where}: generator returned rows for another datatype or size")
    if not all(isinstance(value, str) for value in frame["data"]):
        raise ValueError(f"{where}: data must be strings")
    counts = frame.groupby("trial").size()
    expected = rows_per_trial(problem_name)
    if sorted(counts.index) != list(range(trials)) or (counts != expected).any():
        raise ValueError(f"{where}: expected {trials} trials with {expected} row(s) each")
    if is_boolean_problem(problem_name):
        for trial, group in frame.groupby("trial"):
            if sorted(map(str, group["expected_output"])) != ["False", "True"]:
                raise ValueError(f"{where}/trial={trial}: expected one True and one False example")


def generate_problem_data(problem_name: str, data_types: list[str], ns: list[int], examples: int, seed: int = 0) -> pd.DataFrame:
    """Return all examples for one problem, with an ``id`` column first.

    Requested datatypes the problem does not support are skipped. Expected
    outputs are stored as strings so every problem has one column type.
    """
    problem = get_problem(problem_name)
    trials = examples // rows_per_trial(problem_name)
    if trials == 0:
        raise ValueError(f"{problem_name}: examples must be >= {rows_per_trial(problem_name)}")
    boolean = is_boolean_problem(problem_name)
    supported = [dtype.value for dtype in get_supported_data_types(problem_name) if dtype.value in data_types]

    frames = []
    for data_type in supported:
        for n in ns:
            random.seed(group_seed(seed, problem_name, data_type, n))
            frame = problem.generate(data_type, n, examples).reset_index(drop=True)
            _validate_group(problem_name, frame, data_type, n, trials)
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=EXAMPLE_COLUMNS)
    frame = pd.concat(frames, ignore_index=True)
    frame["expected_output"] = frame["expected_output"].map(str)
    frame["n"] = frame["n"].astype("int64")
    frame["trial"] = frame["trial"].astype("int64")
    frame["id"] = [
        example_id(problem_name, row.data_type, row.n, row.trial, row.expected_output if boolean else None)
        for row in frame.itertuples()
    ]
    if frame["id"].duplicated().any():
        raise ValueError(f"{problem_name}: generated duplicate example IDs")
    return frame[EXAMPLE_COLUMNS]


def data_path(data_dir: str | Path, problem_name: str) -> Path:
    return Path(data_dir) / f"{problem_name}.jsonl"


def write_examples(frame: pd.DataFrame, path: Path) -> None:
    """Write examples as JSONL atomically, so an interrupted write keeps the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as f:
        for row in frame[EXAMPLE_COLUMNS].itertuples(index=False):
            record = dict(zip(EXAMPLE_COLUMNS, row))
            record["n"], record["trial"] = int(record["n"]), int(record["trial"])
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def read_examples(path: Path) -> pd.DataFrame:
    """Read a JSONL examples file without pandas type inference."""
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return pd.DataFrame(records, columns=EXAMPLE_COLUMNS)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(data_dir: str | Path) -> dict:
    """Return ``{problem: entry}`` from the data manifest, or ``{}`` if there is none."""
    path = Path(data_dir) / MANIFEST_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update_manifest(data_dir: str | Path, problem_name: str, entry: dict) -> None:
    """Record one problem file's generation settings and hash, keeping other entries."""
    manifest = read_manifest(data_dir)
    manifest[problem_name] = entry
    path = Path(data_dir) / MANIFEST_NAME
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(config_path: str = "config.json", data_dir: str = "data") -> int:
    data = load_config(config_path)["data"]
    failures = []
    for problem_name in data["problems"]:
        try:
            frame = generate_problem_data(
                problem_name, data["data_types"], data["ns"], data["examples"], data["seed"],
            )
        except Exception:
            logger.exception("Failed to generate %s", problem_name)
            failures.append(problem_name)
            continue
        if frame.empty:
            logger.info("Skipping %s: no requested datatype is supported", problem_name)
            continue
        path = data_path(data_dir, problem_name)
        write_examples(frame, path)
        update_manifest(data_dir, problem_name, {
            "seed": data["seed"],
            "data_types": list(dict.fromkeys(frame["data_type"])),
            "ns": data["ns"],
            "examples": data["examples"],
            "sha256": file_sha256(path),
        })
        logger.info("Wrote %d examples for %s", len(frame), problem_name)
    if failures:
        logger.error("Generation failed for: %s", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main(args.config, args.data_dir))
