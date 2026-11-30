"""notebooks/A5_extensions.ipynb, executed."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook(cells=[
    md("# Assignment 5: extension notebook\nRuns the submitted functions and tests the claims further. "
       "Built with AI assistance (Claude)."),
    code("import sys\nimport numpy as np\nimport pandas as pd\nsys.path.insert(0, '../src')\nimport followups\nS = followups.S"),
    md("## A shared seed: how often does each intended move slip?"),
    code("pd.DataFrame({'same seed': followups.rollout((True, 50_000)), 'separate seeds': followups.rollout((False, 50_000))},\n"
         "             index=S.ACTIONS).round(3)"),
    code("followups.coupled_value(), float(followups.V_RANDOM[followups.START])"),
    md("## TD(0) with step 0.01, five seeds each: error at 30, 300, 3000 episodes and the late estimate of V(S)"),
    code("rows = {label: np.mean([followups.td_run(('0.01', seed, shared)) for seed in range(5)], axis=0)\n"
         "        for label, shared in [('same seed', True), ('separate seeds', False)]}\n"
         "pd.DataFrame(rows, index=['rms 30', 'rms 300', 'rms 3000', 'V(S) late']).round(3)"),
    md("## Where the best policy changes"),
    code("followups.crossovers()"),
    md("## Exploring never: the chance of any reward"),
    code("followups.never_explores()"),
    md("## Q-learning and SARSA, 10 seeds (the full run in results/ uses 200)"),
    code("pairs = [followups.run_pair(seed) for seed in range(10)]\n"
         "pd.DataFrame({k: [np.mean([p[k]['late'] for p in pairs]), np.mean([p[k]['value'] for p in pairs])]\n"
         "              for k in ('Q-learning', 'SARSA')}, index=['training return', 'policy value']).round(4)")])
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks/A5_extensions.ipynb")
print("notebook written")
