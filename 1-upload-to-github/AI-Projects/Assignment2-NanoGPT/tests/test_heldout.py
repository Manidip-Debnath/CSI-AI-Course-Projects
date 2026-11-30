import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_held_out_numbers_match_the_documents():
    report = json.loads((ROOT / "results/heldout/scores.json").read_text())
    assert report["quick_check_only"] is False
    for key in ("window_128", "own_window"):
        s = report["summary"][key]
        for name in ("baseline", "final"):
            values = [r[key] for r in report["runs"][name].values()]
            assert len(values) == 3
            assert abs(sum(values) / 3 - s[name]["mean"]) < 1e-9
            cell = f"{s[name]['mean']:.4f} +/- {s[name]['sd']:.4f}"
            for doc in ("README.md", "docs/SUMMARY.md", "docs/RETRAIN.md"):
                assert cell in (ROOT / doc).read_text(), (doc, cell)
