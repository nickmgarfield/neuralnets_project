"""Runs the examples in docstrings and README files, and checks their output."""

import contextlib
import doctest
import importlib.util
import io
import pathlib
import re

import pytest

import birches

_ROOT = pathlib.Path(birches.__file__).parent
_MODULES = sorted(
    ".".join(("birches", *path.relative_to(_ROOT).with_suffix("").parts))
    for path in _ROOT.rglob("*.py")
    if path.name != "__init__.py"
)
# These need the extra "house", which the library alone does not install.
_HOUSE_MODULES = {"birches.common.parallel"} | {
    name
    for name in _MODULES
    if name.startswith("birches.house.")
    and name
    not in (
        "birches.house.building",
        "birches.house.geometry",
        "birches.house.insulation",
        "birches.house.air_leakage",
        "birches.house.windows",
    )
}


@pytest.mark.parametrize("name", _MODULES)
def test_examples_work(name):
    if name in _HOUSE_MODULES and importlib.util.find_spec("ochre") is None:
        pytest.skip("needs OCHRE")
    result = doctest.testmod(importlib.import_module(name))
    assert result.failed == 0


@pytest.mark.parametrize("path", ["README.md", "birches/README.md"])
def test_guide_examples_print_what_they_show(path):
    text = (_ROOT.parent / path).read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```\n\n((?:    [^\n]+\n)+)", text, re.DOTALL)
    assert examples and len(examples) == text.count("```python")
    for code, shown in examples:
        if re.search("HouseSimulation|compute_zone_loss", code) and importlib.util.find_spec("ochre") is None:
            continue
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(code, {})
        assert "".join(f"    {line}\n" for line in printed.getvalue().splitlines()) == shown


@pytest.mark.parametrize("path", ["birches/README.md", "examples/README.md", "CONTRIBUTING.md", "CLAUDE.md"])
def test_relative_links_lead_somewhere(path):
    file = _ROOT.parent / path
    links = re.findall(r"\]\(([^)#]+)[^)]*\)", file.read_text(encoding="utf-8"))
    missing = [link for link in links if "://" not in link and not (file.parent / link).exists()]
    assert links and not missing
