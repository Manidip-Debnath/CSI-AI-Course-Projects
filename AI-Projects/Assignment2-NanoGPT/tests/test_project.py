"""CPU tests: no data, no GPU."""
import json
import re
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.modules.setdefault("submitted_notebook", types.ModuleType("submitted_notebook"))
import extract  # noqa: E402
import model  # noqa: E402


@pytest.fixture(scope="module")
def ns():
    return model.load()


@pytest.fixture(scope="module")
def runs():
    return json.loads((ROOT / "results/runs.json").read_text())


@pytest.mark.parametrize("changes,expected", [({}, 822016), ({"block_size": 256}, 838400)])
def test_parameter_counts(ns, changes, expected):
    assert ns["GPT"](ns["GPTConfig"](**changes)).num_params() == expected


@pytest.mark.parametrize("name", ["GPT", "RoPEGPT"])
def test_model_is_causal(ns, name):
    torch.manual_seed(0)
    net = ns[name](ns["GPTConfig"]()).eval()
    x = torch.randint(96, (1, 32))
    y = x.clone()
    y[0, 20:] = (y[0, 20:] + 1) % 96
    with torch.no_grad():
        assert torch.allclose(net(x)[0][:, :20], net(y)[0][:, :20], atol=1e-5)


def test_budget_and_schedule(ns):
    cfg = ns["GPTConfig"](block_size=256)
    assert ns["training_flops"](cfg, 838400, 14715, 8) <= 2e14
    assert ns["get_lr"](14715, 3e-3, 3e-4, 100, 14715) == pytest.approx(3e-4)


def test_logs_agree_with_tables(runs):
    assert runs["final"]["T256 bs8"] == 0.7016 and len(runs["final"]) == 11
    assert runs["seeds"]["T256 bs8"][0] == runs["final"]["T256 bs8"]
    for c in runs["curves"].values():
        assert len(c["step"]) == len(c["val"]) > 2 and c["step"] == sorted(c["step"])


def test_results_match_the_notebook(runs):
    assert extract.main() == runs


def test_page_images_exist():
    for link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)|src=\"([^\"]+)\"", (ROOT / "README.md").read_text()):
        assert (ROOT / (link[0] or link[1])).exists(), link


def test_no_course_data():
    assert not [p for p in ROOT.rglob("*") if p.name.startswith("tinystories") or p.suffix == ".pt"]
