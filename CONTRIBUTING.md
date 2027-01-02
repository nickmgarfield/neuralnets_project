# Contributing

## Setup

Install [uv](https://docs.astral.sh/uv/), clone the repository and run `uv sync`. Then put `uv run` in front of each
command, as in `uv run ruff check .`.

| To | Run |
|---|---|
| Check the code style | `ruff check .` and `ruff format .` |
| Check the types | `mypy` |
| Run the tests | `python -m pytest tests` |
| Repeat the validation of a model | `python -m studies.validate_boiler`, or another script in `studies/` |
| Redraw the figures of the examples | `python examples/make_figures.py` |

To add a dependency, run `uv add` for the library, `uv add --group studies` for the studies, or `uv add --group dev` for
tools, and commit the updated `uv.lock`.

## Writing

Documentation is reviewed as strictly as code. The rule for every docstring, comment, error message and README is:

> **Use the standard term, and put the general case first.**

If the trade has a word for it, such as *R-value*, *load* or *COP*, use that word. Introduce a class by what it is for
everyone, and leave edge cases for last. [CLAUDE.md](CLAUDE.md) explains the rule with examples from real reviews. The
skills in [.claude/skills/](.claude/skills/README.md) give the details for each kind of text.

Docstrings follow the Google format, with the type of each argument and result:

```text
outdoor_temp_f (float | np.ndarray): Outdoor temperature.
```

List the errors a function raises on purpose. Dataclasses list `Attributes:`, without types. Give the main classes an
`Example:`, which the tests run.

## Code style

The code follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), with two exceptions:
lines can be 120 characters long, and classes, functions and constants can be imported by name.

**Classes are nouns** that make sense on their own, because users see them as `birches.HeatPump`. Name an enum of types
`...Type`, such as `FoundationType`, and give its members text values. Put numbers that belong to the members in a table
next to it, because Python merges enum members with equal values.

**Functions start with a verb**, so that autocomplete groups them:

| Verb | Meaning | Example |
|---|---|---|
| `compute_` | Returns a quantity and changes nothing | `compute_flue_loss` |
| `run_` | Returns full performance at given conditions, or advances a simulation | `run_at_load`, `run_hour` |
| `from_` | Class method that creates an object | `WoodStove.from_type` |
| `create_`, `load_`, `list_`, `replace_` | As the word says | `load_field_units` |

**Conditions are keyword arguments**, as in `heat_pump.run_at_load(12_000, outdoor_temp_f=17)`. Loads and temperatures
are all plain numbers, and nobody would notice if two of them were swapped.

**Names include the unit**: `outdoor_temp_f`, `heat_btu_per_h`, `BTU_PER_KWH`. Use US units. Fractions and efficiencies
need no unit. Each quantity has one name everywhere: `room_temp_f` is the room temperature, and `setting_f` is the
thermostat setting.

**Modules are named for what they contain**, and general enough that a newcomer would look there. Code that several models
share goes in `birches.common`. [birches/README.md](birches/README.md) lists the modules.

**Create objects with class methods**, such as `DuctSystem.from_house` or `Building.from_toml`, so that users find them on
the class.

**Every constant cites its source**: a link to the publication, or the script in `studies/` that fitted it. Mark a value
without a source `ASSUMED:`. List publications in [data/references.md](data/references.md).

**Invalid input raises an error.** Public classes check their attributes in `__post_init__` with the functions in
`birches/common/checks.py`, and the message names the argument. A calibration warns with `CalibrationWarning` if the fit is
poor. NaN in the weather or load gives NaN in the result. Add invalid values to `tests/test_checks.py`.

**All code has type hints.** An argument that accepts a number or an array has the type `Numbers`, from
`birches/common/arrays.py`. Results are NumPy arrays, even for a single number.

## Pull requests

GitHub runs the style check, type check and all tests on every push, on Python 3.11 and 3.12. It also tests the basic
install on Python 3.13. The steps are in `.github/workflows/checks.yml`.

To close an issue automatically, put `Fixes #12` in the commit message.

## Releases

1. Add the changes to `CHANGELOG.md` under the new version.
2. Run `uv version --bump minor`, or `patch` if nothing changes for users. Merge the updated `pyproject.toml` and
   `uv.lock` into `main`.
3. On GitHub, publish a release with a new tag: `v` and the version, such as `v0.2.0`.

`.github/workflows/release.yml` then runs all checks and uploads the library to
[PyPI](https://pypi.org/project/birches/). It stops if the tag doesn't match the version. PyPI never accepts the same
version twice, so fix a mistake with a new version.

PyPI also shows `README.md`, and relative links don't work there. Use full URLs in that file.

## Papers

Papers in `docs/` follow [docs/style-guide.md](docs/style-guide.md). After you change one, run
`uv run python docs/pdfs/make_pdfs.py` to update its PDF, and `uv run python -m docs.figures.make_figures` to redraw the
figures.
