"""Load the definitions from the submitted notebook without running its tests or printing.

Only imports, functions and the constant tables are executed, so the code tested here
is the submitted code itself and not a copy of it.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "submission/notebook/Debnath_DUU_1_Notebook.ipynb"
CONSTANTS = {"BATCHES", "DEMANDS", "PRICE", "P_DEMAND", "U_BAKERY", "FORECASTS", "L_FORECAST", "L_BETTER",
             "FORECAST_PRICE", "U_FRAUD", "WEALTH", "PLANS", "U_CAR", "P_car", "L_CAM"}


def _keep(node):
    if isinstance(node, ast.FunctionDef):
        return True
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return not any(a.name.startswith("matplotlib") for a in node.names)
    if isinstance(node, ast.Assign):
        names = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        return bool(names & CONSTANTS)
    return False


def load():
    scope = {"__name__": "submitted"}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            body = [n for n in ast.parse("".join(cell["source"])).body if _keep(n)]
            exec(compile(ast.Module(body=body, type_ignores=[]), NOTEBOOK.name, "exec"), scope)
    return SimpleNamespace(**scope)
