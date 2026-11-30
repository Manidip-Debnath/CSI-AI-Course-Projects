"""docs/demo.html = src/demo_template.html with the three saved CartPole policies written into it."""
import json

import submitted

ROOT = submitted.ROOT


def main():
    policies = json.loads((ROOT / "results/policies.json").read_text())
    html = (ROOT / "src/demo_template.html").read_text(encoding="utf-8")
    (ROOT / "docs/demo.html").write_text(html.replace("/*POLICIES*/null", json.dumps(policies, separators=(",", ":"))),
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
