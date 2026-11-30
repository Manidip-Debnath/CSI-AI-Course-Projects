"""docs/demo.html: a self-contained page filled with the logged curves."""
import json

import style

ROOT = style.ROOT
R = json.loads((ROOT / "results/runs.json").read_text())
keep = ["default", "T128 bs32", "T256 bs16", "T256 bs8", "T256 bs16 lr4e-3", "T384 bs8", "T512 bs8", "T128 bs8",
        "T256 bs8 d96", "T256 bs8 L6", "T256 bs8 d192", "T256 bs8 drop0.1", "RoPE full seed1337"]
data = {k: {"step": R["curves"][k]["step"], "val": R["curves"][k]["val"]} for k in keep}
(ROOT / "docs/demo.html").write_text((ROOT / "src/demo_template.html").read_text().replace("__DATA__", json.dumps(data)))
print("demo written")
