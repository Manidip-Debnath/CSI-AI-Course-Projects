"""Checks added after the submission. Writes results/followups.json.

    python src/followups.py            full run (a few minutes)
    python src/followups.py --games 20 quick run
"""
import argparse
import json
import math
import random
from functools import lru_cache
from multiprocessing import Pool

import submitted

S, G = submitted.search(), submitted.games()
game = G.TicTacToe()
VARIANTS = {"provided": (0.0, "ucb"), "most visited": (0.0, "visits"),
            "draw credit": (0.5, "ucb"), "both changes": (0.5, "visits")}


# ---------- route finding: every ordered pair of cities, not only four ----------
def run(problem, f):
    """Best-first search as submitted, also counting expansions."""
    count = [0]
    original = problem.actions

    def counted(state):
        count[0] += 1
        return original(state)

    problem.actions = counted
    node = S.best_first_search(problem, f)
    problem.actions = original
    return node.path_cost, count[0]


def routes():
    pairs = [(a, b) for a in sorted(S.vertices) for b in sorted(S.vertices) if a != b]
    ucs = {}
    for a, b in pairs:
        p = S.RouteProblem(a, b, map=S.romania)
        ucs[a, b] = run(p, S.g)
    rows = []
    for name, w, greedy in [("UCS", 0, False), ("A*", 1, False), ("WA* 1.4", 1.4, False),
                            ("WA* 2", 2, False), ("WA* 5", 5, False), ("greedy", None, True)]:
        ratios, expanded, fewer, more = [], 0, 0, 0
        for a, b in pairs:
            p = S.RouteProblem(a, b, map=S.romania)
            f = (lambda n: p.h(n)) if greedy else (lambda n, w=w: S.g(n) + w * p.h(n))
            cost, n = run(p, f)
            ratios.append(cost / ucs[a, b][0])
            expanded += n
            fewer += n < ucs[a, b][1]
            more += n > ucs[a, b][1]
        rows.append({"algorithm": name, "pairs": len(pairs),
                     "optimal": sum(r < 1 + 1e-9 for r in ratios),
                     "mean_ratio": sum(ratios) / len(ratios), "worst_ratio": max(ratios),
                     "mean_expanded": expanded / len(pairs), "fewer_than_ucs": fewer, "more_than_ucs": more})
    return rows


# ---------- tic-tac-toe: exact values and exhaustive checks ----------
@lru_cache(None)
def value(state):
    """True value of a position for the player to move."""
    if game.is_terminal(state):
        return game.utility(state, state.to_move)
    return max(-value(game.result(state, a)) for a in game.actions(state))


def positions():
    seen, out = set(), []

    def walk(s):
        if s in seen or game.is_terminal(s):
            return
        seen.add(s)
        out.append(s)
        for a in game.actions(s):
            walk(game.result(s, a))

    walk(game.initial)
    return out


def worst_case(choose):
    """Every opponent reply against `choose`, as X and as O."""
    out = {}
    for me in "XO":
        games, worst, memo = 0, 1, {}

        def walk(s):
            nonlocal games, worst
            if game.is_terminal(s):
                games += 1
                worst = min(worst, game.utility(s, me))
            elif s.to_move == me:
                if s not in memo:
                    memo[s] = choose(s)
                walk(game.result(s, memo[s]))
            else:
                for a in game.actions(s):
                    walk(game.result(s, a))

        walk(game.initial)
        out[me] = {"games": games, "worst": worst}
    return out


def depth_exhaustive():
    return [{"depth": d, **worst_case(lambda s, d=d: G.h_alphabeta_search(game, s, cutoff=G.cutoff_depth(d))[1])}
            for d in range(9)]


def ablation():
    """Separate the two things that make the 'depth-limited' search cheap: the cutoff and the cache."""
    def search(depth_limit, cache):
        counted = G.CountCalls(G.TicTacToe())
        if cache:
            limit = 99 if depth_limit is None else depth_limit
            G.h_alphabeta_search(counted, counted.initial, cutoff=G.cutoff_depth(limit))
            return counted._counts["result"]

        def rec(s, alpha, beta, depth, maximise):
            if counted.is_terminal(s):
                return counted.utility(s, "X")
            if depth_limit is not None and depth > depth_limit:
                return 0
            v = -math.inf if maximise else math.inf
            for a in counted.actions(s):
                v2 = rec(counted.result(s, a), alpha, beta, depth + 1, not maximise)
                v = max(v, v2) if maximise else min(v, v2)
                if maximise:
                    alpha = max(alpha, v)
                    if v >= beta:
                        break
                else:
                    beta = min(beta, v)
                    if v <= alpha:
                        break
            return v

        rec(counted.initial, -math.inf, math.inf, 0, True)
        return counted._counts["result"]

    return {"neither": search(None, False), "cutoff only": search(6, False),
            "cache only": search(None, True), "both": search(6, True)}


def cache_errors():
    """The provided cache is keyed on the board only, so it ignores the alpha-beta window."""
    all_positions = positions()
    wrong_value = wrong_move = 0
    for s in all_positions:
        v, m = G.h_alphabeta_search(game, s, cutoff=G.cutoff_depth(9))
        wrong_value += v != value(s)
        wrong_move += -value(game.result(s, m)) != value(s)
    return {"positions": len(all_positions), "wrong_value": wrong_value, "suboptimal_move": wrong_move}


# ---------- MCTS: many more games than in the submission ----------
def mcts_player(n, draw, final):
    def choose(g, state):
        if (draw, final) == (0.0, "ucb"):
            return G.monte_carlo_tree_search(state, g, N=n)  # the submitted function itself
        root = G.mcts_tree(state, g, N=n, draw_value=draw)
        key = G.ucb if final == "ucb" else (lambda c: c.N)
        return root.children[max(root.children, key=key)]
    return choose


@lru_cache(None)
def first_optimal(state):
    return G.alphabeta_search(game, state)[1]


def opponent(kind):
    if kind == "random":
        return lambda g, s: random.choice(sorted(g.actions(s)))
    if kind == "perfect, fixed moves":
        return lambda g, s: first_optimal(s)
    return lambda g, s: random.choice(sorted(a for a in g.actions(s)
                                             if -value(g.result(s, a)) == value(s)))


def match(job):
    """`games` games, half as X and half as O. Wins, draws, losses for MCTS."""
    n, variant, kind, games, seed = job
    random.seed(seed)
    me, other = mcts_player(n, *VARIANTS[variant]), opponent(kind)
    tally = [0, 0, 0]
    for i in range(games):
        mark = "X" if i % 2 == 0 else "O"
        players = {mark: me, ("O" if mark == "X" else "X"): other}
        end = G.play_game(G.TicTacToe(), players)
        u = G.TicTacToe().utility(end, mark)
        tally[0 if u > 0 else 1 if u == 0 else 2] += 1
    return {"simulations": n, "variant": variant, "opponent": kind, "games": games,
            "wins": tally[0], "draws": tally[1], "losses": tally[2]}


def tournaments(games, workers):
    kinds = ["perfect, fixed moves", "perfect, random among best", "random"]
    jobs = [(1000, v, k, games) for v in VARIANTS for k in kinds]
    jobs += [(n, v, "random", games) for n in (10, 30, 100, 300, 3000) for v in ("provided", "both changes")]
    jobs += [(n, v, "perfect, random among best", games)
             for n in (100, 300, 3000) for v in ("provided", "both changes")]
    jobs = [(*job, 1000 + i) for i, job in enumerate(jobs)]  # a fixed seed per match
    rows = []
    with Pool(workers) as pool:
        for row in pool.imap(match, jobs, chunksize=1):
            rows.append(row)
            print(len(rows), "of", len(jobs), row, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    out = {"routes_all_pairs": routes(), "depth_exhaustive": depth_exhaustive(),
           "work_ablation": ablation(), "cache_errors": cache_errors(),
           "mcts": tournaments(args.games, args.workers)}
    (submitted.ROOT / "results" / "followups.json").write_text(json.dumps(out, indent=1))
    for key, val in out.items():
        print(key)
        for row in (val if isinstance(val, list) else [val]):
            print("  ", row)


if __name__ == "__main__":
    main()
