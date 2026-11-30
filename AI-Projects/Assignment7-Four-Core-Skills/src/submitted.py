"""Run the submitted notebook's code cells in order and return their definitions.

Plotting is switched off and printed output is discarded, so the functions tested here are
the submitted ones and not copies.
"""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "submission/notebook/four_core_skills_completed.ipynb"
_CACHE = None


def load():
    global _CACHE
    if _CACHE is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        scope, text, show = {"__name__": "submitted"}, io.StringIO(), plt.show
        plt.show = lambda *a, **k: plt.close("all")
        try:
            with contextlib.redirect_stdout(text):
                for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
                    if cell["cell_type"] == "code":
                        exec(compile("".join(cell["source"]), NOTEBOOK.name, "exec"), scope)
        finally:
            plt.show = show
        scope["printed"] = text.getvalue()
        _CACHE = SimpleNamespace(**scope)
    return _CACHE
