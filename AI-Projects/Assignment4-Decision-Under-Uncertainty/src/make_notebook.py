"""notebooks/A4_extensions.ipynb, executed."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook(cells=[
    md("# Assignment 4: extension notebook\nRuns the submitted functions and tests the claims further. "
       "Built with AI assistance (Claude)."),
    code("import sys\nimport pandas as pd\nsys.path.insert(0, '../src')\nimport followups"),
    md("## Is the 30,380 dollar saving typical? 1,000 simulated samples"),
    code("d = followups.fraud_seeds()\n{k: v for k, v in d.items() if k != 'gains'}"),
    md("## The threshold when scores are not calibrated (expected dollars per transaction)"),
    code("pd.DataFrame(followups.miscalibration())"),
    md("## Trusting a forecast record that is wrong"),
    code("f = followups.forecast_checks()\n{k: v for k, v in f.items() if k != 'curve'}"),
    md("## The belief estimated from a short sales history"),
    code("pd.DataFrame(followups.prior_from_history())"),
    md("## Insurance under other utility functions"),
    code("pd.DataFrame(followups.insurance())"),
    md("## Edge cases"),
    code("followups.edge_cases()")])
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks/A4_extensions.ipynb")
print("notebook written")
