"""Imports OCHRE, and explains how to install it if it is missing."""

import contextlib
import importlib.util
import sys
import types
from collections.abc import Iterator

__all__ = ["Envelope", "envelope_utils", "load_csv"]


@contextlib.contextmanager
def _replace_missing_tkinter() -> Iterator[None]:
    """Lets OCHRE load on systems without tkinter.

    OCHRE imports tkinter for a graphical interface that birches never opens. The placeholder is removed afterwards, so
    that other libraries don't mistake it for the real one.
    """
    if importlib.util.find_spec("tkinter") is not None:
        yield
        return
    names = ("tkinter", "tkinter.filedialog")
    for name in names:
        sys.modules[name] = types.ModuleType(name)
    vars(sys.modules["tkinter"])["filedialog"] = sys.modules["tkinter.filedialog"]
    try:
        yield
    finally:
        for name in names:
            del sys.modules[name]


try:
    import pandas  # noqa: F401
    import pvlib  # noqa: F401

    with _replace_missing_tkinter():
        from ochre.Models import Envelope as Envelope
        from ochre.utils import envelope as envelope_utils
        from ochre.utils.base import load_csv as load_csv
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        f"Simulating a house needs {error.name}, which is not installed. Install this package with its 'house' extra, "
        "on Python 3.11 or 3.12.",
        name=error.name,
    ) from error
