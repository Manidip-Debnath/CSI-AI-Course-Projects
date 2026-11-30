"""Tests of the submitted functions and of the numbers the README states."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import followups  # noqa: E402

S, G, START = followups.S, followups.G, followups.START
R = json.loads((ROOT / "results/followups.json").read_text())


def test_planning_numbers():
    V, sweeps = S.value_iteration(S.P, S.R, G)
    assert sweeps == 22 and V[START] == pytest.approx(0.5452, abs=5e-5)
    assert S.policy_evaluation(S.P, S.R, S.pi_random, G)[START] == pytest.approx(-0.5950, abs=5e-5)
    assert S.policy_evaluation(S.P, S.R, S.pi_safe, G)[START] == pytest.approx(0.5416, abs=5e-5)


def test_model_rows_are_probabilities():
    for slip in (0.0, 0.1, 0.7):
        P, _ = S.build_model(slip)
        assert np.all(P >= 0)
        assert np.allclose(P[S.LIVE].sum(axis=2), 1)


def test_value_iteration_beats_every_random_deterministic_policy():
    best = followups.V_STAR
    rng = np.random.default_rng(1)
    for _ in range(200):
        pi = np.eye(4)[rng.integers(4, size=S.N_STATES)]
        assert np.all(S.policy_evaluation(S.P, S.R, pi, G) <= best + 1e-9)


def test_updates_match_hand_calculation():
    Q = np.array([[0.0, 0.0], [0.5, 0.3], [0.4, 0.8], [0.0, 0.0]])
    assert S.q_update(Q, 1, 0, 0.0, 2, False, 0.1, 0.9) == pytest.approx(0.22)
    V = np.array([0.5, 0.6, 0.7, 0.0])
    assert S.td_update(V, 1, 0.0, 2, False, 0.1, 0.9) == pytest.approx(0.03)


def test_q_learning_with_the_submitted_seeds():
    Q, _ = S.q_learning(S.LedgeWorld(S.SLIP, 3), 5000, 0.1, G, 0.1, np.random.default_rng(3))
    assert followups.learned_value(Q) == pytest.approx(0.5416, abs=5e-5)


def test_shared_seed_makes_only_left_slip():
    shared = followups.rollout((True, 20_000))
    separate = followups.rollout((False, 20_000))
    assert shared[:3] == [0, 0, 0] and 0.37 < shared[3] < 0.43
    assert all(0.08 < v < 0.12 for v in separate)


def test_coupled_world_value():
    assert followups.coupled_value() == pytest.approx(R["coupling"]["coupled_world_value"])
    assert followups.coupled_value() == pytest.approx(-0.6278, abs=5e-4)


def test_crossovers_and_never_exploring():
    assert followups.crossovers() == pytest.approx(R["crossovers"], abs=1e-6)
    assert followups.never_explores()["per_episode"] == pytest.approx(6.63e-6, rel=0.01)


def test_readme_numbers_come_from_the_results():
    text = (ROOT / "README.md").read_text()
    for value in (f"{R['coupling']['coupled_world_value']:.3f}", f"{R['sarsa']['mean_gap']:.4f}",
                  f"{R['crossovers']['slip_up_beats_right_at_S']:.4f}", f"{100 * R['exploration']['0.1']['reach_best_route']:.1f}%"):
        assert value in text


def test_readme_links_exist():
    import re
    text = (ROOT / "README.md").read_text()
    for link in re.findall(r"\]\(([^)#]+)\)|src=\"([^\"]+)\"", text):
        target = link[0] or link[1]
        assert (ROOT / target).exists(), target
