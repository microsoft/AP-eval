import asyncio
import json
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

import run_experiments as rx
from data_generation import read_manifest


class FakeUsage(SimpleNamespace):
    def model_dump(self, **_):
        return dict(self.__dict__)


class FakeRouter:
    """Stands in for litellm.Router; fails for prompts matching ``fail_if``."""

    def __init__(self, fail_if=lambda prompt: False):
        self.fail_if = fail_if
        self.calls = []

    async def acompletion(self, model, messages, response_format, **params):
        prompt = messages[0]["content"]
        self.calls.append({"model": model, "prompt": prompt, "response_format": response_format, **params})
        if self.fail_if(prompt):
            raise RuntimeError("simulated provider failure")
        field = next(iter(response_format.model_fields))
        message = SimpleNamespace(content=json.dumps({field: 0}), reasoning_content=None)
        return SimpleNamespace(
            id="resp-1", model="fake", choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=FakeUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12,
                            completion_tokens_details={"reasoning_tokens": 1, "audio_tokens": 0},
                            latency_checkpoint={"engine_ttft_ms": 5}),
        )


def execute(run, data_dir, results_dir, router):
    return asyncio.run(rx.execute_run(run, data_dir, results_dir, router_factory=lambda _: router))


def all_records(results_dir, run):
    return [r for p in sorted((results_dir / run["name"]).glob("*.jsonl")) for r in rx.read_records(p)]


def test_run_saves_records_and_resumes_only_unfinished_examples(small_setup):
    run, data_dir, results_dir = small_setup
    failing = FakeRouter(fail_if=lambda prompt: "minimum value" in prompt)
    first = execute(run, data_dir, results_dir, failing)
    assert first == {"selected": 8, "already_done": 0, "pending": 8, "succeeded": 4, "failed": 4}
    assert all(call["temperature"] == 0 and call["model"] == run["name"] for call in failing.calls)

    records = all_records(results_dir, run)
    assert len(records) == 8
    succeeded = [r for r in records if r["error"] is None]
    assert succeeded[0]["usage"] == {
        "prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
        "completion_tokens_details": {"reasoning_tokens": 1},
    }
    assert "response_id" not in succeeded[0]
    assert all(r["error"]["message"] == "simulated provider failure" for r in records if r["error"])

    retry = FakeRouter()
    second = execute(run, data_dir, results_dir, retry)
    assert second["pending"] == first["failed"] == len(retry.calls)
    assert {r["id"] for r in records if r["error"]} == {r["id"] for r in all_records(results_dir, run)[8:]}

    third = execute(run, data_dir, results_dir, router=None)
    assert third == {"selected": 8, "already_done": 8, "pending": 0, "succeeded": 0, "failed": 0}


def test_run_stops_after_consecutive_failures(small_setup, monkeypatch):
    monkeypatch.setattr(rx, "MAX_CONSECUTIVE_FAILURES", 3)
    run, data_dir, results_dir = small_setup
    router = FakeRouter(fail_if=lambda prompt: True)
    summary = execute({**run, "max_concurrency": 1}, data_dir, results_dir, router)
    assert summary["failed"] == 3 and summary["succeeded"] == 0 and len(router.calls) == 3


def test_save_responses_off_keeps_only_the_answer(small_setup):
    run, data_dir, results_dir = small_setup
    execute({**run, "save_responses": False}, data_dir, results_dir, FakeRouter())
    records = all_records(results_dir, run)
    assert len(records) == 8
    for r in records:
        assert "content" not in r and "reasoning_content" not in r
        assert r["answer"] in (0, False)
        assert r["usage"]["prompt_tokens"] == 10
    # Records without raw responses still count as completed work.
    assert execute({**run, "save_responses": False}, data_dir, results_dir, router=None)["pending"] == 0


def test_save_responses_default_keeps_raw_text(small_setup):
    run, data_dir, results_dir = small_setup
    execute(run, data_dir, results_dir, FakeRouter())
    records = all_records(results_dir, run)
    assert all("content" in r and "answer" not in r for r in records)


def test_run_json_records_each_invocation(small_setup):
    run, data_dir, results_dir = small_setup
    data = {"seed": 0, "examples": 2}
    failing = FakeRouter(fail_if=lambda prompt: "minimum value" in prompt)
    asyncio.run(rx.execute_run(run, data_dir, results_dir, router_factory=lambda _: failing, data=data))
    retry = {**run, "rpm": 120, "save_responses": False}
    asyncio.run(rx.execute_run(retry, data_dir, results_dir, router_factory=lambda _: FakeRouter(), data=data))
    # Neither a dry run nor a run with nothing pending adds an entry.
    asyncio.run(rx.execute_run(retry, data_dir, results_dir, router_factory=None, dry_run=True))
    asyncio.run(rx.execute_run(retry, data_dir, results_dir, router_factory=lambda _: FakeRouter()))

    manifest = json.loads((results_dir / run["name"] / "run.json").read_text())
    assert manifest["model"] == run["model"] and manifest["params"] == run["params"]
    first, second = manifest["invocations"]
    assert set(first) == {"started_at", "data", "data_files", "run"}
    assert first["run"] == run and first["data"] == data
    assert first["data_files"] == {p: read_manifest(data_dir)[p] for p in run["problems"]}
    assert second["run"]["rpm"] == 120 and second["run"]["save_responses"] is False


def test_changed_prompt_is_rerun(small_setup):
    run, data_dir, results_dir = small_setup
    execute(run, data_dir, results_dir, FakeRouter())
    path = results_dir / run["name"] / "Min.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    stale = json.loads(lines[0])
    stale["prompt_sha256"] = "an older prompt"
    path.write_text("\n".join([json.dumps(stale), *lines[1:]]) + "\n", encoding="utf-8")
    router = FakeRouter()
    assert execute(run, data_dir, results_dir, router)["pending"] == 1


def test_reusing_run_name_with_different_settings_is_rejected(small_setup):
    run, data_dir, results_dir = small_setup
    execute(run, data_dir, results_dir, FakeRouter())
    with pytest.raises(ValueError, match="different settings"):
        execute({**run, "params": {"temperature": 1}}, data_dir, results_dir, FakeRouter())


def test_dry_run_makes_no_calls_or_files(small_setup):
    run, data_dir, results_dir = small_setup
    summary = asyncio.run(rx.execute_run(run, data_dir, results_dir, router_factory=None, dry_run=True))
    assert summary["pending"] == 8
    assert not results_dir.exists()


def test_missing_or_insufficient_data_is_an_error(small_setup):
    run, data_dir, results_dir = small_setup
    with pytest.raises(ValueError, match="regenerate"):
        execute({**run, "ns": [5, 10, 25]}, data_dir, results_dir, FakeRouter())
    (data_dir / "Min.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="data_generation"):
        execute(run, data_dir, results_dir, FakeRouter())


def test_data_not_matching_the_manifest_is_an_error(small_setup):
    run, data_dir, results_dir = small_setup
    with pytest.raises(ValueError, match="seed 0, but the config uses seed 1"):
        asyncio.run(rx.execute_run(run, data_dir, results_dir, router_factory=None, dry_run=True, data={"seed": 1}))
    path = data_dir / "Min.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("Min/", "Min-edited/"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        execute(run, data_dir, results_dir, FakeRouter())
    (data_dir / "manifest.json").unlink()
    with pytest.raises(ValueError, match="does not match"):
        execute({**run, "problems": ["Majority1"]}, data_dir, results_dir, FakeRouter())


def test_truncated_last_line_is_ignored(tmp_path):
    path = tmp_path / "Min.jsonl"
    path.write_text('{"id": "a", "error": null}\n{"id": "b", "err', encoding="utf-8")
    assert [r["id"] for r in rx.read_records(path)] == ["a"]


def test_rate_limiter_spaces_requests():
    async def three_waits():
        limiter = rx.RateLimiter(rpm=600)
        start = time.monotonic()
        for _ in range(3):
            await limiter.wait()
        return time.monotonic() - start

    assert asyncio.run(three_waits()) >= 0.19


def test_litellm_router_and_hook_end_to_end(small_setup, tmp_path, monkeypatch):
    """Real LiteLLM Router (mock_response) with a hook supplying deployment params."""
    (tmp_path / "fake_hook.py").write_text(textwrap.dedent("""
        def litellm_params(run):
            return {"model": "openai/hooked-model", "api_key": "test-key",
                    "mock_response": '{"min": ' + str(run["hook_options"]["answer"]) + '}'}
    """), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("fake_hook", None)
    run, data_dir, results_dir = small_setup
    run = {**run, "problems": ["Min"], "params": {}, "hook": "fake_hook", "hook_options": {"answer": 3}, "num_retries": 0}
    summary = asyncio.run(rx.execute_run(run, data_dir, results_dir))
    assert summary["succeeded"] == 4 and summary["failed"] == 0
    records = all_records(results_dir, run)
    assert {r["content"] for r in records} == {'{"min": 3}'}
    assert all(r["usage"]["total_tokens"] > 0 for r in records)
    assert json.loads((results_dir / run["name"] / "run.json").read_text())["hook"] == "fake_hook"
