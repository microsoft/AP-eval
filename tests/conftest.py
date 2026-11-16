import json
from pathlib import Path

import pytest

import data_generation
from config import load_config


def write_config(tmp_path: Path, data: dict, runs: list) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"data": data, "runs": runs}), encoding="utf-8")
    return path


SMALL_DATA = {"problems": ["Min", "Majority1"], "data_types": ["integer"], "ns": [5, 10], "examples": 2}
SMALL_RUN = {"name": "fake-run", "model": "openai/fake", "params": {"temperature": 0}}


@pytest.fixture
def small_setup(tmp_path):
    """A small config with generated data; returns (run, data_dir, results_dir)."""
    config_path = write_config(tmp_path, SMALL_DATA, [SMALL_RUN])
    data_dir = tmp_path / "data"
    assert data_generation.main(str(config_path), str(data_dir)) == 0
    return load_config(config_path)["runs"][0], data_dir, tmp_path / "results"
