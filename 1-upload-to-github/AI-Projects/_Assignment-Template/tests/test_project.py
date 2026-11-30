from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_layout():
    for path in ("README.md", "docs/SUMMARY.md", "docs/SCOPE.md", "submission/README.md"):
        assert (ROOT / path).exists(), path
