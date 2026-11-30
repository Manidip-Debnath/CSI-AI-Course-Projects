"""notebooks/A2_extensions.ipynb, executed."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook(cells=[
    md("# Assignment 2: extension notebook\nReads the logged results and rechecks them on a CPU. Nothing is retrained. Built with AI assistance (Claude)."),
    code("import sys, json\nsys.path.insert(0, '../src')\nimport extract, checks\nruns = extract.main()\nresult = checks.main()"),
    md("## Parameters and compute: rebuilt against logged"),
    code("for name, c in result['compute'].items():\n    print(f\"{name:16s} {c['params']:>10,d} (log {c['params_logged']:,})  {c['flops']:.4e} (log {c['flops_logged']:.2e})\")"),
    md("## Causality"),
    code("result['causality']"),
    md("## Seeds and RoPE (Welch tests, 3 seeds per group)"),
    code("for k in ['seeds', 'rope35', 'ropefull']:\n    print(k, {a: round(b, 4) for a, b in result[k].items()})"),
    md("## Window-length effect"),
    code("print(runs['window'])\nresult['window']"),
    md("## Logged training curves"),
    code("import matplotlib.pyplot as plt\nfor n in ['T128 bs32', 'T256 bs8', 'T512 bs8']:\n    c = runs['curves'][n]\n    plt.plot(c['step'], c['val'], label=n)\n"
         "plt.yscale('log'); plt.xlabel('step'); plt.ylabel('validation loss'); plt.legend(); plt.show()")])
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks/A2_extensions.ipynb")
print("notebook written")
