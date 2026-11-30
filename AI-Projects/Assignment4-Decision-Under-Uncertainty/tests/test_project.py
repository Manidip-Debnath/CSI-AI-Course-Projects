"""Tests of the submitted functions and of the numbers the README states."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import followups  # noqa: E402

S = followups.S
R = json.loads((ROOT / "results/followups.json").read_text())


def problems(n=300):
    rng = np.random.default_rng(11)
    for _ in range(n):
        actions, states, results = rng.integers(1, 7), rng.integers(2, 7), rng.integers(2, 6)
        yield (rng.dirichlet(np.ones(states)), rng.dirichlet(np.ones(results), size=states),
               rng.normal(scale=100, size=(actions, states)))


def test_bakery_numbers():
    assert np.allclose(S.expected_utilities(S.P_DEMAND, S.U_BAKERY), [300, 450, 350])
    assert S.plan_with_evidence(S.P_DEMAND, S.L_FORECAST, S.U_BAKERY)[1] == [0, 1, 2]
    assert S.value_of_information(S.P_DEMAND, S.L_FORECAST, S.U_BAKERY) == pytest.approx(22)
    assert S.value_of_information(S.P_DEMAND, S.L_BETTER, S.U_BAKERY) == pytest.approx(95.5)
    assert S.evpi(S.P_DEMAND, S.U_BAKERY) == pytest.approx(120)


def test_information_bounds_on_random_problems():
    for prior, L, U in problems():
        voi = S.value_of_information(prior, L, U)
        assert -1e-9 <= voi <= S.evpi(prior, U) + 1e-9


def test_vectorised_functions_match_plain_python():
    for prior, L, U in problems():
        eu = [sum(p * u for p, u in zip(prior, row)) for row in U]
        assert np.allclose(S.expected_utilities(prior, U), eu)
        joint = [p * l for p, l in zip(prior, L[:, 0])]
        assert np.allclose(S.posterior(prior, L[:, 0]), [j / sum(joint) for j in joint])


def test_threshold_and_certainty_equivalent():
    t = S.threshold(S.U_FRAUD)
    assert t == pytest.approx(0.1)
    assert S.expected_utilities([t, 1 - t], S.U_FRAUD)[0] == pytest.approx(S.expected_utilities([t, 1 - t], S.U_FRAUD)[1])
    ce = S.certainty_equivalent([10_000, 2_000], [0.98, 0.02], math.log, math.exp)
    assert 10_000 - ce == pytest.approx(316.76, abs=0.01)


def test_submitted_sample_numbers():
    scores, labels = S.make_transactions()
    assert S.average_utility(0.1, scores, labels, S.U_FRAUD) == pytest.approx(-4.17)
    assert S.average_utility(0.5, scores, labels, S.U_FRAUD) == pytest.approx(-7.208)


def test_exact_utility_formula_matches_simulation():
    scores, labels = S.make_transactions(400_000, seed=5)
    for t in (0.1, 0.5):
        assert S.average_utility(t, scores, labels, S.U_FRAUD) == pytest.approx(followups.true_utility(t), abs=0.1)
    assert followups.true_utility(0.1) > max(followups.true_utility(t) for t in (0.08, 0.12))


def test_recorded_follow_ups():
    d = R["fraud_seeds"]
    assert d["seeds"] == len(d["gains"]) == 1000
    assert d["gain_seed0"] == pytest.approx(30380)
    assert d["gain_seed0"] < d["gain_percentiles"][1]
    assert followups.miscalibration(n_fits=2)[3]["t_star"] == pytest.approx(R["miscalibration"][3]["t_star"])
    assert followups.insurance()[1]["ln_buys_below_wealth"] == pytest.approx(R["insurance"][1]["ln_buys_below_wealth"])


def test_trusting_a_wrong_forecast_can_cost_money():
    useless = np.full((3, 3), 1 / 3)
    assert S.value_of_information(S.P_DEMAND, useless, S.U_BAKERY) == pytest.approx(0)
    assert followups.realised_value(S.L_FORECAST, useless) == pytest.approx(-250 / 3)


def test_edge_cases_as_documented():
    assert followups.edge_cases()["list_labels"] != followups.edge_cases()["array_labels"]
    assert np.allclose(S.posterior(S.P_DEMAND, np.zeros(3)), S.P_DEMAND)


def test_repository_files():
    for path in ["submission/notebook/Debnath_DUU_1_Notebook.ipynb", "submission/report/Debnath_DUU_2_Report.pdf",
                 "assets/banner.gif", "assets/glance.svg", "docs/demo.html"]:
        assert (ROOT / path).stat().st_size > 1000, path
