"""Tests of the submitted functions and of the numbers the README states."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cartpole_runs  # noqa: E402
import followups  # noqa: E402

S = followups.S
R = json.loads((ROOT / "results/followups.json").read_text())


def test_bandit_numbers():
    for b, v in ((0.0, 0.1225), (0.5, 0.06), (1.0, 0.1225)):
        mean, var = S.estimate_mean_var(np.zeros(2), S.P_PAY, b)
        assert np.allclose(mean, [-0.05, 0.05]) and np.allclose(var, [v, v])


def test_best_baseline_formula_against_a_search():
    grid = np.linspace(0, 1, 1001)
    for pi_b in (0.2, 0.5, 0.9):
        found = grid[np.argmin([followups.variance(pi_b, b) for b in grid])]
        assert found == pytest.approx(followups.best_constant_baseline(pi_b), abs=1e-3)


def test_group_mean_scale():
    out = followups.group_baseline(0.8)
    assert out["group mean"] == pytest.approx(0.75) and out["leave one out"] == pytest.approx(1.0)


def test_vectorised_bandit_matches_the_submitted_step():
    rng = np.random.default_rng(0)
    z, gap = np.zeros(2), 0.0
    for _ in range(50):
        pi_b = 0.5 * (1 + np.tanh(gap / 2))
        arm, reward = int(rng.random() < pi_b), float(rng.random() < 0.5)
        z = S.bandit_step(z, arm, reward, 0.7, 0.3)
        gap += 2 * 0.7 * (reward - 0.3) * (arm - pi_b)
        assert z[1] - z[0] == pytest.approx(gap)


def test_added_loop_matches_the_submitted_training():
    """With plain reward-to-go weights the added loop must reproduce train_reinforce exactly."""
    torch.set_num_threads(1)
    ours = cartpole_runs.train_extra("to-go", 1, n_updates=3)[2]
    theirs = S.train_reinforce("to-go", 1, n_updates=3)[2]
    assert np.array_equal(ours["lengths"], theirs["lengths"])
    assert np.allclose(ours["w_rms"], theirs["w_rms"])


def test_saved_runs_are_complete():
    runs = json.loads((ROOT / "results/cartpole.json").read_text())["runs"]
    for variant, n in cartpole_runs.PLAN.items():
        assert sorted(r["seed"] for r in runs if r["variant"] == variant) == list(range(n))


def test_readme_numbers_come_from_the_results():
    text = (ROOT / "README.md").read_text()
    import summarise
    for variant in cartpole_runs.PLAN:
        assert f"| {summarise.stats(variant)['mean']:.0f} |" in text
    assert f"{R['baseline_table'][2]['best_b']:.2f}" in text
    assert f"{100 * R['recovery']['recovered_by_2000']:.1f}%" in text


def test_readme_links_exist():
    text = (ROOT / "README.md").read_text()
    for link in re.findall(r"\]\(([^)#]+)\)|src=\"([^\"]+)\"", text):
        target = link[0] or link[1]
        assert (ROOT / target).exists(), target
