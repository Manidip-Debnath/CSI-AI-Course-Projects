"""Checks of the retraining kit that need no download and no GPU."""
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import retrain  # noqa: E402


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    data, out = tmp_path_factory.mktemp("data"), tmp_path_factory.mktemp("out")
    random.seed(0)
    for name, n in (("train_first40MB.txt", 600), ("train_40to45MB.txt", 600)):
        stories = [f"Once upon a time, Lily had a ball. Number {random.randint(0, 10**9)}." for _ in range(n)]
        (data / name).write_text("<|endoftext|>".join(stories))
    retrain.main(["--quick", "--data", str(data), "--out", str(out)])
    return out


def test_quick_run_writes_every_output(quick):
    report = json.loads((quick / "scores.json").read_text())
    assert report["quick_check_only"] is True
    assert set(report["summary"]) == {"window_128", "own_window"}
    assert json.loads((quick / "replay.json").read_text())["samples"][0]["step"] == 0
    assert "const MODEL = {" in (quick / "playground.html").read_text()


def test_step_counts_match_the_submitted_notebook():
    logged = json.loads((ROOT / "results/checks.json").read_text())["compute"]
    assert retrain.SETTINGS["baseline"][2] == logged["T128 bs32"]["steps"]
    assert retrain.SETTINGS["final"][2] == logged["T256 bs8"]["steps"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_engine_matches_pytorch(quick, tmp_path):
    space = retrain.load()
    torch.manual_seed(3)
    model = space["GPT"](space["GPTConfig"](n_layer=2, n_head=2, n_embd=32)).eval()
    retrain.export(model, tmp_path / "page.html")
    html = (tmp_path / "page.html").read_text()
    data = re.search(r'<script id="model">const MODEL = (.*?);</script>', html, re.S).group(1)
    engine = re.search(r'<script id="engine">(.*?)</script>', html, re.S).group(1)
    ids = [retrain.STOI[c] for c in "Once upon a time"]
    script = tmp_path / "run.js"
    script.write_text(engine + f"\nconst s = module.exports({data}).session(); let r;"
                      f"for (const i of {ids}) r = s.step(i); console.log(JSON.stringify(Array.from(r.logits)));")
    got = torch.tensor(json.loads(subprocess.check_output(["node", str(script)])))
    with torch.no_grad():
        expected = model(torch.tensor([ids]))[0][0, -1]
    assert torch.allclose(got, expected, atol=1e-4)
