"""Build docs/demo.html: the reproduced network plus a train-it-yourself playground.

No data points are embedded; only a coarse near/far mask derived from them (results/near_mask.json).
"""
import json

import numpy as np

import mlp

z = np.load(mlp.ROOT / "results/reproduced.npz")
weights = {"mu": z["mu"].tolist(), "sd": z["sd"].tolist(),
           "layers": [{"w": z[f"net_{i}_weight"].tolist(), "b": z[f"net_{i}_bias"].tolist()} for i in (0, 2, 4)]}
page = (mlp.ROOT / "src/demo_template.html").read_text().replace("__WEIGHTS__", json.dumps(weights, separators=(",", ":")))
page = page.replace("__MASK__", (mlp.ROOT / "results/near_mask.json").read_text())
(mlp.ROOT / "docs/demo.html").write_text(page)
print("docs/demo.html", len(page) // 1024, "KB")
