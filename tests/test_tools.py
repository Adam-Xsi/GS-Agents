import math

import pytest

from gs_agents.tools import CalculatorError, NotesSearch, ToolError, ToolRegistry, default_registry, safe_eval
from gs_agents.tools.calculator import calculator


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("3 * 25", 75),
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("-7 // 2", -4),
        ("7 % 3", 1),
        ("2 ** 10", 1024),
        ("sqrt(16) + abs(-2)", 6),
        ("round(10 / 3, 2)", 3.33),
        ("max(1, 5, 3)", 5),
        ("1 / 4", 0.25),
    ],
)
def test_calculator_evaluates_arithmetic(expression, expected):
    assert safe_eval(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "(1).__class__",
        "[1, 2][0]",
        "x + 1",
        "'a' * 3",
        "lambda: 1",
        "2 ** 100000",
        "9 ** 9 ** 9",
        "1 / 0",
        "2 +",
        "True + 1",
        "1" * 300,
    ],
)
def test_calculator_rejects_unsafe_or_invalid_input(expression):
    with pytest.raises(CalculatorError):
        safe_eval(expression)


def test_calculator_returns_text():
    assert calculator("3 * 25") == "75"
    assert calculator("1 / 4") == "0.25"
    assert math.isclose(safe_eval("0.1 + 0.2"), 0.3)


@pytest.fixture
def notes_dir(tmp_path):
    (tmp_path / "litho.md").write_text(
        "# Lithography\n\n## Yellow light\n\nPhotoresist is sensitive to ultraviolet light, so bays use yellow light.\n\n"
        "## Wafers\n\nA wafer holds many dies.\n",
        encoding="utf-8",
    )
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "agents.md").write_text(
        "# Agents\n\nAn agent repeats plan, act and observe.\n", encoding="utf-8"
    )
    (tmp_path / "ignore.txt").write_text("yellow light in a text file", encoding="utf-8")
    return tmp_path


def test_notes_search_ranks_matching_section_first(notes_dir):
    search = NotesSearch(notes_dir)
    hits = search.search("why yellow light")
    assert hits[0][1].heading == "Yellow light"
    assert hits[0][1].file == "litho.md"


def test_notes_search_finds_nested_files_and_ignores_non_markdown(notes_dir):
    search = NotesSearch(notes_dir)
    result = search("agent observe")
    assert "sub/agents.md" in result
    assert "ignore.txt" not in search("yellow light")


def test_notes_search_reports_no_match(notes_dir):
    assert NotesSearch(notes_dir)("quantum chromodynamics") == "No notes matched 'quantum chromodynamics'."


def test_notes_search_rejects_empty_query(notes_dir):
    with pytest.raises(ToolError):
        default_registry(notes_dir).call("search_notes", {"query": "   "})


def test_notes_search_does_not_follow_symlinks_outside(notes_dir, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "secret.md"
    outside.write_text("# Secret\n\nconfidential token value\n", encoding="utf-8")
    (notes_dir / "link.md").symlink_to(outside)
    assert NotesSearch(notes_dir)("confidential token") == "No notes matched 'confidential token'."


def test_registry_lists_default_tools(notes_dir):
    registry = default_registry(notes_dir)
    assert registry.names() == ["calculator", "search_notes"]
    assert "calculator(expression: string)" in registry.describe()


def test_registry_validates_calls(notes_dir):
    registry = default_registry(notes_dir)
    assert registry.call("calculator", {"expression": "6 * 7"}) == "42"
    with pytest.raises(ToolError, match="unknown tool"):
        registry.call("web_search", {"query": "x"})
    with pytest.raises(ToolError, match="missing argument"):
        registry.call("calculator", {})
    with pytest.raises(ToolError, match="unknown argument"):
        registry.call("calculator", {"expr": "1"})
    with pytest.raises(ToolError, match="calculator failed"):
        registry.call("calculator", {"expression": "__import__('os')"})


def test_registry_rejects_duplicate_names(notes_dir):
    registry = default_registry(notes_dir)
    with pytest.raises(ValueError):
        registry.register(registry._tools["calculator"])
