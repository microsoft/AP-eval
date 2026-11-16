import pytest

from config import load_config
from conftest import SMALL_DATA, SMALL_RUN, write_config
from utils import get_problem_registry


def test_run_defaults_come_from_data_section(tmp_path):
    config = load_config(write_config(tmp_path, SMALL_DATA, [SMALL_RUN]))
    run = config["runs"][0]
    assert run["problems"] == ["Min", "Majority1"]
    assert run["ns"] == [5, 10]
    assert run["examples"] == 2
    assert run["hook"] is None and run["rpm"] is None
    assert run["save_responses"] is True
    assert config["data"]["seed"] == 0


def test_all_problems_shorthand(tmp_path):
    config = load_config(write_config(tmp_path, {**SMALL_DATA, "problems": "all"}, []))
    assert config["data"]["problems"] == list(get_problem_registry())


@pytest.mark.parametrize("data, runs, message", [
    ({**SMALL_DATA, "trials": 3}, [], "unknown field"),
    ({**SMALL_DATA, "problems": ["Nope"]}, [], "unknown problem"),
    ({**SMALL_DATA, "ns": [4]}, [], "integers >= 5"),
    ({**SMALL_DATA, "data_types": ["float"]}, [], "float"),
    (SMALL_DATA, [{**SMALL_RUN, "ns": [5, 50]}], "not in the data section"),
    (SMALL_DATA, [{**SMALL_RUN, "examples": 3}], "between 1 and data.examples"),
    (SMALL_DATA, [{**SMALL_RUN, "name": "bad/name"}], "name"),
    (SMALL_DATA, [{**SMALL_RUN, "reasoning_effort": "low"}], "unknown field"),
    (SMALL_DATA, [{**SMALL_RUN, "save_responses": "false"}], "save_responses"),
    (SMALL_DATA, [SMALL_RUN, SMALL_RUN], "Duplicate run names"),
])
def test_invalid_configs_are_rejected(tmp_path, data, runs, message):
    with pytest.raises(ValueError, match=message):
        load_config(write_config(tmp_path, data, runs))
