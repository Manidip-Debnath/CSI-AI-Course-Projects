"""Load the definitions from the submitted notebook without running its experiments.

Only imports, functions, classes and constants are executed, so the code tested here is
the submitted code itself and not a copy of it.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "submission/notebook/policy_gradients_completed.ipynb"
CONSTANTS = {"ARMS", "P_PAY", "GAMMA", "N_EPISODES", "N_UPDATES", "SEEDS", "VARIANTS", "SETTINGS", "N_RUNS", "N_PULLS"}


def _keep(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return True
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return not any(a.name.startswith("matplotlib") for a in node.names)
    if isinstance(node, ast.Assign):
        targets = [e for t in node.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])]
        return all(isinstance(t, ast.Name) and t.id in CONSTANTS for t in targets)
    return False


def load():
    scope = {"__name__": "submitted"}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        body = [n for n in ast.parse("".join(cell["source"])).body if _keep(n)]
        exec(compile(ast.Module(body=body, type_ignores=[]), NOTEBOOK.name, "exec"), scope)
    return SimpleNamespace(**scope)
