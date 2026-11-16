from pathlib import Path

import example_prompts


def test_example_prompts_file_is_up_to_date():
    committed = Path(example_prompts.OUTPUT).read_text(encoding="utf-8").replace("\r\n", "\n")
    assert committed == example_prompts.render(), "run `python example_prompts.py` and commit example_prompts.md"
