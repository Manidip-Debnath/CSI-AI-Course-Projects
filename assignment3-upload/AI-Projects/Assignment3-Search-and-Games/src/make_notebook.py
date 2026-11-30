"""notebooks/A3_extensions.ipynb, executed."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook(cells=[
    md("# Assignment 3: extension notebook\nRuns the submitted functions and rechecks the claims. Built with AI assistance (Claude)."),
    code("import sys, json\nimport pandas as pd\nsys.path.insert(0, '../src')\nimport followups\nR = json.load(open('../results/followups.json'))"),
    md("## Six strategies over all 380 city pairs"),
    code("pd.DataFrame(followups.routes())"),
    md("## Can a depth cut-off player lose? Every opponent reply"),
    code("pd.DataFrame([{'depth': r['depth'], 'worst as X': r['X']['worst'], 'worst as O': r['O']['worst']} for r in followups.depth_exhaustive()])"),
    md("## Cut-off against cache, and errors from the supplied cache"),
    code("followups.ablation(), followups.cache_errors()"),
    md("## MCTS (saved results of the long run)"),
    code("pd.DataFrame(R['mcts'])")])
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
(ROOT / "notebooks").mkdir(exist_ok=True)
NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks/A3_extensions.ipynb")
print("notebook written")
