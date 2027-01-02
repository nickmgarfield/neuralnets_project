"""Tests that the models work as an installed library, where only the model folder and its dependencies exist."""

import pathlib
import re
import subprocess
import sys

import pytest

import birches

_REPO_DIR = pathlib.Path(__file__).parents[1]


def _run_without(modules: list[str], program: str) -> str:
    """Runs a program in a process where some modules cannot be imported, and returns what it prints."""
    # A process of its own, because this one has imported the modules already.
    block = f"import sys\nsys.modules.update(dict.fromkeys({modules}))\n"
    result = subprocess.run(
        [sys.executable, "-c", block + program], check=True, cwd=_REPO_DIR, capture_output=True, text=True
    )
    return result.stdout


def test_equipment_needs_only_numpy_and_scipy():
    program = "import birches; print(birches.HeatPump(24_000, None).run_at_load(12_000, outdoor_temp_f=17).power_kw)"
    power_kw = float(_run_without(["ochre", "pandas", "pvlib", "pyarrow", "threadpoolctl", "sklearn"], program))
    assert power_kw == float(birches.HeatPump(24_000, None).run_at_load(12_000, outdoor_temp_f=17).power_kw)


def test_missing_simulator_is_explained():
    program = """
try:
    import birches
    birches.HouseSimulation
except ModuleNotFoundError as error:
    print(error)
"""
    message = _run_without(["ochre"], program)
    assert "ochre" in message
    assert "'house' extra" in message


@pytest.mark.parametrize("package", ["birches", "birches.house"])
def test_all_names_can_be_imported_without_the_simulator(package):
    program = f"""
import inspect
import {package}
from {package} import *
inspect.getmembers({package})
print(Building.__name__, "HouseSimulation" in dir({package}))
"""
    assert _run_without(["ochre", "pandas", "pvlib", "pyarrow", "threadpoolctl"], program).split() == [
        "Building",
        "False",
    ]


def test_package_holds_its_data():
    assert (pathlib.Path(birches.__file__).parent / "heat_pump" / "r410a.json").exists()


@pytest.mark.parametrize("package", [birches, birches.boiler, birches.furnace, birches.heat_pump, birches.house])
def test_every_public_name_can_be_used(package):
    for name in package.__all__:
        assert getattr(package, name) is not None
        assert name in dir(package)


def test_unknown_names_are_rejected():
    with pytest.raises(AttributeError, match="Boilr"):
        birches.Boilr  # noqa: B018


def test_readme_works_on_pypi():
    # PyPI shows the README, where a relative link leads nowhere.
    root = "https://github.com/nickmgarfield/birches/blob/main/"
    links = re.findall(r"\]\(([^)]+)\)", (_REPO_DIR / "README.md").read_text())
    assert all(link.startswith("https://") for link in links)
    raw = "https://raw.githubusercontent.com/nickmgarfield/birches/main/"
    paths = [link.removeprefix(root) for link in links if link.startswith(root)]
    paths += [link.removeprefix(raw) for link in links if link.startswith(raw)]
    assert any(path.endswith(".png") for path in paths)
    assert paths and all((_REPO_DIR / path).exists() for path in paths)


def test_version_is_that_of_the_project():
    stated = re.search(r'^version = "(.+)"$', (_REPO_DIR / "pyproject.toml").read_text(), re.MULTILINE)
    assert stated and birches.__version__ == stated.group(1)
