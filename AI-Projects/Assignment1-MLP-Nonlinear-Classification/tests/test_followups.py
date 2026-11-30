import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_followup_results_match_the_write_up():
    r = json.loads((ROOT / "results/followups.json").read_text())
    text = (ROOT / "docs/FOLLOWUPS.md").read_text()
    names = ("one network's confidence", "ensemble disagreement", "ensemble average confidence")
    for share in ("0.99", "0.97", "0.95", "0.9"):
        row = " | ".join(f"{100 * r['selective'][n][share]:.2f}%" for n in names)
        assert row in text
    for key in ("raw", "radius"):
        b = r["boundary"][key]
        assert f"{b['closed_runs']} of {b['runs']} | {b['class0_at_minus8_runs']} of {b['runs']}" in text
