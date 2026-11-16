from pathlib import Path

from utils import DataType, get_problem_registry, get_supported_data_types

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_problem_table_matches_registry():
    rows = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 4 and cells[0] in get_problem_registry():
            rows[cells[0]] = cells[3]
    expected = {}
    for name in get_problem_registry():
        types = get_supported_data_types(name)
        expected[name] = "all" if len(types) == len(DataType) else ", ".join(t.value for t in types)
    assert rows == expected, "update the Problems table in README.md"
