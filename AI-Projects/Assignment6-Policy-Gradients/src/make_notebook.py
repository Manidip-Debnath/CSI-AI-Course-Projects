"""notebooks/A6_extensions.ipynb, executed."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook(cells=[
    md("# Assignment 6: extension notebook\nRuns the submitted functions and tests the claims further. "
       "Built with AI assistance (Claude)."),
    code("import sys\nimport numpy as np\nimport pandas as pd\nsys.path.insert(0, '../src')\nimport followups, summarise, cartpole_runs"),
    md("## The best constant baseline away from the starting point"),
    code("pd.DataFrame(followups.baseline_table()).round(4)"),
    md("## Do the baselines learn differently? (alpha 0.5)"),
    code("pd.DataFrame(followups.learners()).round(4)"),
    md("## Runs stuck on the worse arm after a huge step"),
    code("followups.recovery()"),
    md("## Group baselines, by enumerating all 256 groups"),
    code("followups.group_baseline(0.9)"),
    md("## CartPole: one fresh seed per method (the full 230 runs are in results/cartpole.json)"),
    code("pd.DataFrame([cartpole_runs.one((v, 0)) for v in cartpole_runs.PLAN])[['variant', 'last50', 'greedy', 'w_mean', 'w_rms']].round(1)"),
    md("## Saved runs summarised"),
    code("pd.DataFrame({v: summarise.stats(v) for v in cartpole_runs.PLAN}).T.round(2)")])
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=900, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks/A6_extensions.ipynb")
print("notebook written")
