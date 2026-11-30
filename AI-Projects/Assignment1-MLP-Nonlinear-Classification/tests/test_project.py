import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mlp  # noqa: E402


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, (n, 2)).astype(np.float32)
    return x, (np.hypot(x[:, 0], x[:, 1]) > 1.2).astype(np.int64)


def test_shapes_and_parameter_count():
    m = mlp.MLP()
    assert m(torch.zeros(5, 2)).shape == (5,)
    assert sum(p.numel() for p in m.parameters()) == 4417
    assert sum(p.numel() for p in mlp.MLP(()).parameters()) == 3


def test_standardise_uses_only_the_fitting_set():
    a, b = np.array([[0.0], [2.0]]), np.array([[101.0]])
    sa, sb = mlp.standardise(a, a, b)
    assert np.allclose(sa.ravel(), [-1, 1]) and np.isclose(sb[0, 0], 100)


def test_nonlinear_beats_linear_and_best_epoch_is_restored():
    torch.manual_seed(0)
    x, y = toy()
    scores = {}
    for name, hidden in (("linear", ()), ("mlp", (16, 16))):
        m = mlp.MLP(hidden)
        h = mlp.train(m, x[:400], y[:400], x[400:], y[400:], epochs=30)
        scores[name] = ((mlp.proba(m, x[400:]) > 0.5) == y[400:]).mean()
        assert np.isclose(scores[name], h["best"])
    assert scores["mlp"] > 0.9 > scores["linear"]


def test_saved_weights_give_the_saved_probabilities():
    z = np.load(ROOT / "results/reproduced.npz")
    m = mlp.MLP()
    m.load_state_dict(torch.load(ROOT / "results/model.pt", weights_only=True))
    for k, v in m.state_dict().items():
        assert np.allclose(v.numpy(), z[k.replace(".", "_")])
    r = json.loads((ROOT / "results/results.json").read_text())["reproduction"]
    assert np.isclose(((z["p_val"] > 0.5) == z["y_val"]).mean(), r["val_accuracy"])
    assert sum(map(sum, r["confusion"])) == 600


def test_distance_to_nearest_point():
    from abstain import nearest
    ref = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert np.allclose(nearest(np.array([[0.0, 1.0], [3.0, 3.0]]), ref), [1, 1])
    assert np.allclose(nearest(ref, ref, skip_self=True), [5, 5])


def test_submitted_predictions_format():
    rows = (ROOT / "submission/assignment1_manidipdeb_predictions.csv").read_text().split()
    assert rows[0] == "id,predicted_label" and len(rows) == 1501
    assert [int(r.split(",")[0]) for r in rows[1:]] == list(range(1500))


def test_demo_is_self_contained():
    page = (ROOT / "docs/demo.html").read_text()
    assert "__WEIGHTS__" not in page and "__MASK__" not in page
    assert "<script src=" not in page and "https://" not in page


@pytest.mark.skipif(not (mlp.data_dir() / "train.csv").exists(), reason="course data not present")
def test_submission_reproduces():
    torch.set_num_threads(1)
    r = mlp.reproduce()
    pred = (mlp.proba(r["model"], (r["xte"] - r["mu"]) / r["sd"]) > 0.5).astype(int)
    sub = np.loadtxt(ROOT / "submission/assignment1_manidipdeb_predictions.csv", delimiter=",", skiprows=1, dtype=int)
    assert (pred == sub[:, 1]).all()
