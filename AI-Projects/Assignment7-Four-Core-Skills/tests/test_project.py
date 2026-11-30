"""Tests of the submitted functions and of the numbers the README states."""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import followups as F  # noqa: E402

S = F.S
R = json.loads((ROOT / "results/followups.json").read_text())


def test_all_submitted_tests_pass_and_summary_matches_the_saved_output():
    assert S.printed.count("passed") == 13
    line = lambda text: json.loads([x for x in text.splitlines() if x.startswith("SUMMARY")][0][8:])
    new = line(S.printed)
    old = line((ROOT / "submission/outputs/notebook_outputs.txt").read_text(encoding="utf-8"))
    assert new.keys() == old.keys()
    for key in new:
        assert new[key] == pytest.approx(old[key], abs=1e-3), key


def test_random_tie_search_still_finds_the_cheapest_route():
    rng = np.random.default_rng(1)
    for _ in range(50):
        cost, expanded = F.astar_random_ties(S.FLOOR_GRAPH, S.h_floor, S.FLOOR_START, S.FLOOR_GOAL, rng)
        assert cost == 13 and R["ties"]["Manhattan"]["min"] <= len(expanded) <= R["ties"]["Manhattan"]["max"]


def test_vectorised_knn_matches_the_submitted_function():
    pred = F.knn_all(S.X_train_c, S.y_train_c, S.X_test_c, (1, 5, 15, 40))
    for k, labels in pred.items():
        assert list(labels) == [S.knn_predict(S.X_train_c, S.y_train_c, x, k) for x in S.X_test_c]


def test_vectorised_policy_update_matches_the_submitted_step():
    rng = np.random.default_rng(0)
    z, gap = np.zeros(2), 0.0
    for _ in range(100):
        a = rng.choice(2, size=8, p=S.softmax(z))
        r = (rng.random(8) < S.ON_TIME[a]).astype(float)
        pi = 1 / (1 + math.exp(-gap))
        gap += 2 * np.mean((r - r.mean()) * (a - pi))
        z = S.policy_gradient_step(z, a, r, 1.0)
        assert z[1] - z[0] == pytest.approx(gap)


def test_q_curve_loop_matches_the_submitted_q_learning():
    for seed in range(10):
        assert F._q_curve((0.3, seed, 300, 300))[0] == F._q((0.3, seed, 300))[0]


def test_sensor_is_useless_outside_the_stated_range():
    low, high = R["sensor"]["useful_from"], R["sensor"]["useful_to"]
    for p in (low / 2, high + 0.01, 0.9):
        assert S.value_of_information(p, S.SENSOR, S.UTILITY) == pytest.approx(0, abs=1e-12)
    assert S.value_of_information(0.1, S.SENSOR, S.UTILITY) == pytest.approx(0.63)


def test_readme_numbers_come_from_the_results():
    text = (ROOT / "README.md").read_text()
    assert f"{R['alphabeta'][1]['take 2 first']:,}" in text
    assert f"{100 * R['q']['500'][2]['optimal']:.0f}%" in text
    assert f"{R['ties']['Manhattan']['min']} to {R['ties']['Manhattan']['max']} cells" in text


def test_readme_links_exist():
    text = (ROOT / "README.md").read_text()
    for link in re.findall(r"\]\(([^)#]+)\)|src=\"([^\"]+)\"", text):
        target = link[0] or link[1]
        assert (ROOT / target).exists(), target
