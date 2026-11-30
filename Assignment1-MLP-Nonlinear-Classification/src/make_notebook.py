"""Build and execute notebooks/A1_extensions.ipynb."""
import nbformat as nbf
from nbclient import NotebookClient

import mlp

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# Assignment 1 extensions\nManidip Debnath, Oakland University. Numbers come from `results/results.json`, made by `src/experiments.py`."),
    md("## 1. Rerun the submitted model\nNeeds the course data in `data/` or `A1_DATA`."),
    code("import sys, json\nsys.path.insert(0, '../src')\nimport numpy as np, pandas as pd, torch\nimport mlp\ntorch.set_num_threads(1)\n"
         "r = mlp.reproduce()\nz = (r['x'] - r['mu']) / r['sd']\nv = r['val_idx']\n"
         "print('validation accuracy', ((mlp.proba(r['model'], z[v]) > .5) == r['y'][v]).mean(), 'best epoch', r['best_epoch'])"),
    md("## 2. Claims"),
    code("R = json.load(open('../results/results.json'))\npd.DataFrame(R['baselines'], index=['accuracy']).T"),
    code("pd.DataFrame(R['standardisation']).drop('paired_diff_mean', axis=1).T"),
    md("![scaling](../figures/02_scaling.png)"),
    code("pd.DataFrame(R['sizes']).T"),
    md("![sizes](../figures/03_sizes.png)"),
    md("## 3. Outside the data"),
    code("R['boundary'], R['seeds']"),
    md("![outside](../figures/04_outside_data.png)"),
    md("## 4. Validation optimism and cross-validation"),
    code("R['checkpoint_optimism'], R['cross_validation']"),
    md("## 5. Follow-up experiments\nNumbers come from `results/more_results.json`, made by `src/more_experiments.py`."),
    code("M = json.load(open('../results/more_results.json'))\nM['disagreement'], M['calibration']"),
    md("![disagreement](../figures/06_disagreement.png)\n\n![calibration](../figures/07_calibration.png)\n\nTemperature scaling did not clearly help."),
    code("pd.DataFrame(M['models']).T"),
    md("![models](../figures/08_models.png)"),
    code("pd.DataFrame(M['label_noise']).T"),
    md("![noise](../figures/09_label_noise.png)"),
    code("M['small_networks']  # one run each"),
    md("![small](../figures/10_small_networks.png)"),
]
NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(mlp.ROOT / "notebooks")}}).execute()
nbf.write(nb, mlp.ROOT / "notebooks/A1_extensions.ipynb")
print("notebook written")
