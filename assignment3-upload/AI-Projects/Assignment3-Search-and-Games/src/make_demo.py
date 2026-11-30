"""docs/demo.html with the submitted map built in."""
import json

import submitted

S = submitted.search()
roads = sorted({(*sorted(k), d) for k, d in S.edges.items()})
data = {"cities": S.vertices, "roads": roads}
page = (submitted.ROOT / "src/demo_template.html").read_text().replace("__DATA__", json.dumps(data))
(submitted.ROOT / "docs/demo.html").write_text(page)
print("demo written")
