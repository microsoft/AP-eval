"""Evaluate configured models on generated examples, resuming previous work.

Each run writes to ``results/<run name>/``:

* ``run.json`` records the model, request parameters, and hook. Reusing a run
  name with different settings is an error, so results from different
  conditions are never mixed. Each invocation that sends requests also appends
  the config it used (the run's resolved settings and the data section) and the
  ``data/manifest.json`` entries of the data files it read.
* ``<problem>.jsonl`` gets one record per API attempt, appended as soon as it
  finishes. Records include token usage, any error, and either the raw
  response text or, with ``"save_responses": false``, only the extracted answer.

An example is skipped when the run already has a successful record for the
same example ID and prompt. Failed or missing examples are retried on the next
invocation. Data files must match ``data/manifest.json`` (and the config's
seed), so stale data is an error. Correctness is computed later by
``results_analysis.py``.

Usage: python run_experiments.py [--config config.json] [--runs NAME ...] [--dry-run]
"""

import argparse
import asyncio
import hashlib
import importlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

import pandas as pd
from tqdm import tqdm

from config import load_config
from data_generation import MANIFEST_NAME, data_path, file_sha256, read_examples, read_manifest
from utils import get_problem, get_supported_data_types, parse_answer, rows_per_trial

logger = logging.getLogger("apeval.run_experiments")

IDENTITY_KEYS = ("model", "params", "hook", "hook_options")
# Stop a run early when requests keep failing (e.g. a missing API key); rerun to resume.
MAX_CONSECUTIVE_FAILURES = 10


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def run_identity(run: Dict[str, Any]) -> Dict[str, Any]:
    """Return the settings that define a run's experimental condition."""
    return {key: run[key] for key in IDENTITY_KEYS}


def prepare_run_dir(run: Dict[str, Any], results_dir: Path) -> Path:
    """Create ``results/<name>/run.json``, or check it matches this run's settings."""
    run_dir = results_dir / run["name"]
    path = run_dir / "run.json"
    identity = run_identity(run)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        existing_identity = {key: existing.get(key) for key in IDENTITY_KEYS}
        if existing_identity != identity:
            raise ValueError(
                f"Run '{run['name']}' already exists with different settings:\n"
                f"  existing: {json.dumps(existing_identity, sort_keys=True)}\n"
                f"  config:   {json.dumps(identity, sort_keys=True)}\n"
                "Use a new run name for a different condition."
            )
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {**identity, "created_at": datetime.now(timezone.utc).isoformat(), "invocations": []}
    _write_json(path, manifest)
    return run_dir


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def record_invocation(
    run_dir: Path, run: Dict[str, Any], data: Dict[str, Any] | None, data_files: Dict[str, Any],
) -> None:
    """Append the config and data files used by this invocation to ``run.json``.

    Settings outside the run's identity (e.g. ``rpm`` or ``save_responses``) may
    change between invocations, so each invocation is recorded separately.
    """
    path = run_dir / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.setdefault("invocations", []).append({
        "started_at": datetime.now(timezone.utc).isoformat(),
        "data": data,
        "data_files": data_files,
        "run": run,
    })
    _write_json(path, manifest)


def read_records(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL results file, skipping a line truncated by an interruption."""
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed line %d in %s", number, path)
    return records


def check_data_file(data_dir: Path, problem_name: str, seed: int | None = None) -> Dict[str, Any]:
    """Return the problem's manifest entry, checking the data file is the one it describes."""
    path = data_path(data_dir, problem_name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run data_generation.py first")
    entry = read_manifest(data_dir).get(problem_name)
    if entry is None or entry.get("sha256") != file_sha256(path):
        raise ValueError(
            f"{path} does not match {data_dir / MANIFEST_NAME}; regenerate data with the current config"
        )
    if seed is not None and entry["seed"] != seed:
        raise ValueError(
            f"{path} was generated with seed {entry['seed']}, but the config uses seed {seed}; "
            "regenerate data with the current config"
        )
    return entry


def select_examples(run: Dict[str, Any], problem_name: str, data_dir: Path) -> pd.DataFrame:
    """Return the run's examples for one problem, checking the data covers them."""
    path = data_path(data_dir, problem_name)
    frame = read_examples(path)
    trials = run["examples"] // rows_per_trial(problem_name)
    data_types = [d.value for d in get_supported_data_types(problem_name) if d.value in run["data_types"]]
    selected = frame[
        frame["data_type"].isin(data_types) & frame["n"].isin(run["ns"]) & (frame["trial"] < trials)
    ]
    expected = len(data_types) * len(run["ns"]) * trials * rows_per_trial(problem_name)
    if len(selected) != expected:
        raise ValueError(
            f"{path} has {len(selected)} of the {expected} examples this run needs; "
            "regenerate data with the current config"
        )
    return selected


def pending_examples(
    run: Dict[str, Any], data_dir: Path, run_dir: Path, seed: int | None = None,
) -> tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
    """Return (examples still needing a successful response, total selected, data manifest entries)."""
    pending, total, data_files = [], 0, {}
    for problem_name in run["problems"]:
        problem = get_problem(problem_name)
        data_files[problem_name] = check_data_file(data_dir, problem_name, seed)
        done = {
            (record["id"], record.get("prompt_sha256"))
            for record in read_records(run_dir / f"{problem_name}.jsonl")
            if record.get("error") is None
        }
        selected = select_examples(run, problem_name, data_dir)
        total += len(selected)
        for row in selected.itertuples(index=False):
            prompt = problem.get_prompt(row.data_type).format(data=row.data)
            sha = prompt_sha256(prompt)
            if (row.id, sha) not in done:
                pending.append({
                    "id": row.id, "problem": problem_name, "data_type": row.data_type,
                    "n": int(row.n), "trial": int(row.trial),
                    "expected_output": row.expected_output, "prompt": prompt, "prompt_sha256": sha,
                })
    return pending, total, data_files


class RateLimiter:
    """Space request starts evenly to stay under a requests-per-minute limit.

    LiteLLM's own ``rpm`` setting rejects requests over the limit instead of
    queueing them, so pacing is done here; LiteLLM still handles retries.
    """

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm
        self.next_start = 0.0
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self.lock:
            now = time.monotonic()
            if self.next_start > now:
                await asyncio.sleep(self.next_start - now)
            self.next_start = max(now, self.next_start) + self.interval


def make_router(run: Dict[str, Any]) -> Any:
    """Build a LiteLLM Router for one run, applying the run's hook if any.

    A hook is a module exposing ``litellm_params(run) -> dict``; the returned
    values are merged into the LiteLLM deployment parameters.
    """
    import litellm
    from litellm import Router

    litellm.suppress_debug_info = True
    params: Dict[str, Any] = {"model": run["model"]}
    if run["hook"]:
        params.update(importlib.import_module(run["hook"]).litellm_params(run))
    return Router(
        model_list=[{"model_name": run["name"], "litellm_params": params}],
        num_retries=run["num_retries"],
        timeout=run["timeout"],
    )


def token_counts(usage: Any) -> Dict[str, Any] | None:
    """Keep only token counts; providers may add internal telemetry to usage."""
    if usage is None:
        return None
    details = getattr(usage, "completion_tokens_details", None)
    if isinstance(details, dict):
        reasoning = details.get("reasoning_tokens")
    else:
        reasoning = getattr(details, "reasoning_tokens", None)
    counts = {key: getattr(usage, key, None) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    counts["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return counts


async def call_model(router: Any, run: Dict[str, Any], example: Dict[str, Any]) -> Dict[str, Any]:
    """Make one request (LiteLLM retries internally) and return its record."""
    record = {key: example[key] for key in ("id", "problem", "data_type", "n", "trial", "expected_output", "prompt_sha256")}
    record["started_at"] = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    try:
        response = await router.acompletion(
            model=run["name"],
            messages=[{"role": "user", "content": example["prompt"]}],
            response_format=get_problem(example["problem"]).response_format,
            **run["params"],
        )
    except Exception as error:
        record["latency_s"] = round(time.perf_counter() - start, 3)
        record["error"] = {"type": type(error).__name__, "message": str(error)[:2000]}
        return record
    choice = response.choices[0]
    record.update({
        "latency_s": round(time.perf_counter() - start, 3),
        "error": None,
        "finish_reason": choice.finish_reason,
        "response_model": getattr(response, "model", None),
        "usage": token_counts(getattr(response, "usage", None)),
    })
    if run.get("save_responses", True):
        record["content"] = choice.message.content
        record["reasoning_content"] = getattr(choice.message, "reasoning_content", None)
    else:
        record["answer"] = parse_answer(example["problem"], choice.message.content)
    return record


async def execute_run(
    run: Dict[str, Any],
    data_dir: Path,
    results_dir: Path,
    router_factory: Callable[[Dict[str, Any]], Any] = make_router,
    dry_run: bool = False,
    data: Dict[str, Any] | None = None,
) -> Dict[str, int]:
    """Run all pending examples for one run and return counts.

    When requests are sent, the run's settings, the config's ``data`` section,
    and the manifest entries of the data files used are appended to ``run.json``.
    """
    run_dir = results_dir / run["name"]
    if not dry_run:
        run_dir = prepare_run_dir(run, results_dir)
    seed = data["seed"] if data else None
    pending, total, data_files = pending_examples(run, data_dir, run_dir, seed)
    summary = {"selected": total, "already_done": total - len(pending), "pending": len(pending), "succeeded": 0, "failed": 0}
    if dry_run or not pending:
        return summary

    record_invocation(run_dir, run, data, data_files)
    router = router_factory(run)
    limiter = RateLimiter(run["rpm"]) if run["rpm"] else None
    files: Dict[str, Any] = {}
    examples = iter(pending)
    progress = tqdm(total=len(pending), desc=run["name"], unit="req")
    consecutive_failures = 0

    async def worker() -> None:
        nonlocal consecutive_failures
        for example in examples:
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                return
            if limiter:
                await limiter.wait()
            record = await call_model(router, run, example)
            if example["problem"] not in files:
                files[example["problem"]] = (run_dir / f"{example['problem']}.jsonl").open("a", encoding="utf-8")
            out = files[example["problem"]]
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            summary["failed" if record["error"] else "succeeded"] += 1
            consecutive_failures = consecutive_failures + 1 if record["error"] else 0
            if record["error"]:
                logger.warning("%s failed: %s: %s", example["id"], record["error"]["type"], record["error"]["message"][:300])
            progress.update(1)

    try:
        await asyncio.gather(*(worker() for _ in range(min(run["max_concurrency"], len(pending)))))
    finally:
        progress.close()
        for f in files.values():
            f.close()
    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
        logger.error("%s: stopped after %d consecutive failures; fix the cause and rerun to resume",
                     run["name"], consecutive_failures)
    return summary


async def main(config_path: str, data_dir: str, results_dir: str, run_names: List[str] | None, dry_run: bool) -> int:
    config = load_config(config_path)
    runs = config["runs"]
    if run_names:
        unknown = sorted(set(run_names) - {run["name"] for run in runs})
        if unknown:
            raise ValueError(f"Unknown run name(s): {unknown}")
        runs = [run for run in runs if run["name"] in run_names]
    if not runs:
        logger.warning("No runs configured")
        return 0
    exit_code = 0
    for run in runs:
        summary = await execute_run(run, Path(data_dir), Path(results_dir), dry_run=dry_run, data=config["data"])
        logger.info("%s: %s", run["name"], ", ".join(f"{k}={v}" for k, v in summary.items()))
        if summary["failed"]:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--runs", nargs="+", help="Only execute these run names")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--dry-run", action="store_true", help="Report pending request counts without calling any model")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy"):
        # LiteLLM attaches its own console handler; don't print every message twice.
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLogger().level))
        logging.getLogger(name).propagate = False
    raise SystemExit(asyncio.run(main(args.config, args.data_dir, args.results_dir, args.runs, args.dry_run)))
