"""Tests of the submitted functions and of the numbers the README states."""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import followups  # noqa: E402

S, G = followups.S, followups.G
R = json.loads((ROOT / "results/followups.json").read_text())
PROBLEMS = {"r1": (S.r1, 418, 5), "r2": (S.r2, 910, 14), "r3": (S.r3, 805, 13), "r4": (S.r4, 445, 8)}


@pytest.mark.parametrize("name", PROBLEMS)
def test_astar_cost_and_expansions(name):
    problem, cost, expanded = PROBLEMS[name]
    assert S.astar_search(problem).path_cost == cost
    assert followups.run(problem, lambda n: S.g(n) + problem.h(n)) == (cost, expanded)


def test_heuristic_is_consistent():
    for goal in S.vertices:
        for (a, b), d in S.romania.distances.items():
            h = lambda v: S.straight_line_distance(S.vertices[v], S.vertices[goal])
            assert h(a) <= d + h(b) + 1e-9


def test_all_pairs_table_is_current():
    assert followups.routes() == R["routes_all_pairs"]


def test_minimax_value_and_work():
    for search, calls in [(G.minimax_search, 549945), (G.alphabeta_search, 23177)]:
        game = G.CountCalls(G.TicTacToe())
        assert search(game, game.initial)[0] == 0
        assert game._counts["result"] == calls


def test_minimax_matches_exact_values():
    random.seed(0)
    for state in random.sample(followups.positions(), 150):
        assert G.minimax_search(followups.game, state)[0] == followups.value(state)


def test_perfect_player_never_loses():
    out = followups.worst_case(lambda s: G.alphabeta_search(followups.game, s)[1])
    assert out == {"X": {"games": 188, "worst": 0}, "O": {"games": 733, "worst": 0}}


def test_depth_checks_and_cache_errors_are_current():
    assert followups.depth_exhaustive() == R["depth_exhaustive"]
    assert followups.cache_errors() == R["cache_errors"]
    assert followups.ablation() == R["work_ablation"]


def test_mcts_returns_legal_move_and_takes_a_win():
    random.seed(1)
    game = G.TicTacToe()
    state = game.initial
    for move in [(0, 0), (1, 1), (0, 1), (2, 2)]:
        state = game.result(state, move)
    move = G.monte_carlo_tree_search(state, game, N=1000)
    assert move in game.actions(state)
    assert followups.value(game.result(state, move)) == -1  # the opponent is lost


def test_nobody_beats_the_perfect_player():
    assert all(r["wins"] == 0 for r in R["mcts"] if r["opponent"].startswith("perfect"))
    assert all(r["wins"] + r["draws"] + r["losses"] == r["games"] for r in R["mcts"])


@pytest.mark.parametrize("path", ["README.md", "docs/SUMMARY.md", "docs/FOLLOWUPS.md"])
def test_links_exist(path):
    import re
    page = ROOT / path
    for target in re.findall(r"\]\(([^)#]+)\)|src=\"([^\"]+)\"", page.read_text()):
        link = target[0] or target[1]
        assert (page.parent / link).exists(), link
