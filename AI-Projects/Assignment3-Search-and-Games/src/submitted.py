"""Load the definitions from the submitted notebooks without running their experiments.

Only imports, functions, classes and plain assignments are executed, so the code that is
tested here is the submitted code itself and not a copy of it.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "submission" / "notebook"
SKIP_IMPORTS = ("matplotlib", "pandas", "igraph")


def _keep(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return True
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
        return not any(n.startswith(SKIP_IMPORTS) for n in names)
    if isinstance(node, ast.Assign):
        targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
        return bool(targets & {"infinity", "failure", "cutoff", "vertices", "edges", "romania",
                               "r1", "r2", "r3", "r4"})
    return False


def load(filename):
    cells = json.loads((NOTEBOOKS / filename).read_text(encoding="utf-8"))["cells"]
    scope = {"__name__": "submitted"}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        source = "\n".join(l for l in source.splitlines() if not l.lstrip().startswith(("!", "%")))
        body = [n for n in ast.parse(source).body if _keep(n)]
        exec(compile(ast.Module(body=body, type_ignores=[]), filename, "exec"), scope)
    return SimpleNamespace(**scope)


def search():
    return load("A-star_Debnath.ipynb")


def games():
    return load("Games_and_Monte_Carlo_Tree_Search_Debnath.ipynb")
