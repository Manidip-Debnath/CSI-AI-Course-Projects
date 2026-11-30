"""notebooks/A7_extensions.ipynb, executed."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook(cells=[
    md("# Assignment 7: extension notebook\nRuns the submitted functions and repeats the single runs. "
       "Built with AI assistance (Claude)."),
    code("import sys\nfrom multiprocessing import Pool\nimport pandas as pd\nsys.path.insert(0, '../src')\n"
         "import followups as F\nS = F.S"),
    md("## Expanded cells depend on how ties are broken"),
    code("pd.DataFrame(F.ties(1000)).T"),
    md("## Alpha-beta depends on the move order"),
    code("pd.DataFrame(F.alphabeta_order())"),
    md("## Tree search on a larger game, 40 seeds each"),
    code("import math, numpy as np\npd.DataFrame([{'matches': n, 'iterations': it, 'winning move chosen': "
         "np.mean([F._mcts((n, it, math.sqrt(2), s))[0] for s in range(40)])} for n in (7, 16) for it in (300, 3000)])"),
    md("## Polynomial fits over new data sets"),
    code("F.polynomials(1000)"),
    md("## Where the sensor is worth reading"),
    code("F.sensor()"),
    md("## Q-learning, 100 seeds for each epsilon"),
    code("pd.DataFrame([{'epsilon': e, 'optimal': np.mean([F._q((e, s, 500))[0] for s in range(100)])} for e in (0.1, 0.3, 0.5)])"),
    md("## Optimistic starting values, no random actions"),
    code("F.q_optimistic()"),
    md("## Policy gradient with and without the group baseline"),
    code("pd.DataFrame(F.policy_study(20_000)).round(3)")])
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=900, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks/A7_extensions.ipynb")
print("notebook written")
