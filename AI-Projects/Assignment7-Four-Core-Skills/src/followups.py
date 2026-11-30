"""Repeat the submission's single-run results over many seeds and settings. Writes results/followups.json."""
import heapq
import json
import math
import warnings
from multiprocessing import Pool

import numpy as np

import submitted

S = submitted.load()
G = S.mcts.__globals__
ROOT = submitted.ROOT
RIGHT3 = [S.RIGHT] * 3


# ---- search
def astar_random_ties(graph, h, start, goal, rng):
    """The submitted A* rule, but entries with the same f leave the frontier in a random order."""
    frontier = [(h[start], rng.random(), 0, start)]
    best, expanded = {start: 0}, []
    while frontier:
        _, _, g, place = heapq.heappop(frontier)
        if g > best[place]:
            continue
        expanded.append(place)
        if place == goal:
            return g, expanded
        for nb, length in graph[place].items():
            if g + length < best.get(nb, math.inf):
                best[nb] = g + length
                heapq.heappush(frontier, (g + length + h[nb], rng.random(), g + length, nb))
    return math.inf, expanded


def ties(n=5000):
    rng = np.random.default_rng(0)
    goal = S.FLOOR_GOAL
    out = {}
    for name, h in (("Manhattan", S.h_floor), ("zero", S.h_zero)):
        runs = [astar_random_ties(S.FLOOR_GRAPH, h, S.FLOOR_START, goal, rng) for _ in range(n)]
        count = np.array([len(e) for _, e in runs])
        out[name] = {"costs": sorted({c for c, _ in runs}), "min": int(count.min()), "median": float(np.median(count)),
                     "max": int(count.max())}
    return out


def alphabeta_order():
    rows = []
    for n in (10, 20, 30):
        row = {"n": n, "minimax": S.count_minimax(n)}
        for name, moves in (("take 1 first", (1, 2)), ("take 2 first", (2, 1))):
            S.alphabeta.__globals__["MOVES"] = moves
            visited = [0]
            S.alphabeta(n, True, -math.inf, math.inf, visited)
            row[name] = visited[0]
        S.alphabeta.__globals__["MOVES"] = (1, 2)
        rows.append(row)
    return rows


def _mcts(job):
    n, iterations, c, seed = job
    original = G["ucb1"]
    G["ucb1"] = lambda w, v, p: original(w, v, p, c)
    root = S.mcts(n, iterations, np.random.default_rng(seed))
    G["ucb1"] = original
    best = max(root.children, key=lambda x: x.visits)
    return best.move == S.best_move(n), root.children[0].wins / max(root.children[0].visits, 1)


def mcts_study(pool):
    def run(n, iterations, c, seeds):
        out = pool.map(_mcts, [(n, iterations, c, s) for s in range(seeds)], chunksize=4)
        return {"n": n, "iterations": iterations, "c": c, "seeds": seeds,
                "correct": float(np.mean([o[0] for o in out])), "win_rate_take_1": float(np.median([o[1] for o in out]))}

    c = math.sqrt(2)
    return {"sizes": [run(n, 300, c, 500) for n in (4, 5, 7, 8, 10, 11, 13, 14, 16, 17)],
            "budget": [run(7, it, c, s) for it, s in ((30, 1000), (100, 1000), (300, 1000), (1000, 500), (3000, 200), (10000, 100))],
            "larger_budget": [run(n, it, c, 200) for n in (13, 16) for it in (300, 1000, 3000)],
            "no_bonus": [run(n, 300, 0.0, 1000) for n in (7, 10, 13)],
            "with_bonus": [run(n, 300, c, 1000) for n in (7, 10, 13)]}


# ---- learning from data
def delivery_data(rng):
    d = np.round(rng.uniform(0.5, 5.0, 30), 1)
    m = np.round(4 * d + 6 + rng.normal(0, 2, 30), 1)
    return d[:10], m[:10], d[10:], m[10:]


def polynomials(n=5000):
    rng = np.random.default_rng(0)
    err = np.zeros((n, 3))
    for i in range(n):
        x, y, xt, yt = delivery_data(rng)
        for j, degree in enumerate((1, 3, 9)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                err[i, j] = S.mse(np.polyval(np.polyfit(x, y, degree), xt), yt)
    inside = (S.x_test >= S.x_train.min()) & (S.x_test <= S.x_train.max())
    split = {}
    for degree in (1, 3, 9):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sq = (np.polyval(np.polyfit(S.x_train, S.y_train, degree), S.x_test) - S.y_test) ** 2
        split[str(degree)] = {"all": float(sq.mean()), "inside": float(sq[inside].mean()),
                              "outside": float(sq[~inside].mean()) if (~inside).any() else None,
                              "worst_point_share": float(sq.max() / sq.sum())}
    return {"datasets": n, "line_best": float(np.mean(err.argmin(1) == 0)),
            "median": [float(v) for v in np.median(err, 0)], "p90": [float(v) for v in np.percentile(err, 90, 0)],
            "split": split, "n_inside": int(inside.sum()), "n_outside": int((~inside).sum()),
            "train_range": [float(S.x_train.min()), float(S.x_train.max())]}


def slope(n=4000):
    rng = np.random.default_rng(1)
    out = []
    for m in (10, 30, 100, 1000):
        w = []
        for _ in range(n):
            x = np.round(rng.uniform(0.5, 5.0, m), 1)
            y = np.round(4 * x + 6 + rng.normal(0, 2, m), 1)
            w.append(np.polyfit(x, y, 1)[0])
        out.append({"deliveries": m, "mean_w": float(np.mean(w)), "typical_error": float(np.median(np.abs(np.array(w) - 4)))})
    x = S.x_train
    hessian = 2 * np.array([[np.mean(x * x), x.mean()], [x.mean(), 1.0]])
    return {"by_size": out, "largest_stable_lr": float(2 / np.linalg.eigvalsh(hessian).max())}


def knn_all(Xtr, ytr, X, ks):
    d = ((X[:, None, :] - Xtr[None]) ** 2).sum(2)
    labels = ytr[np.argsort(d, axis=1)]
    ones = labels.cumsum(1)
    return {k: (ones[:, k - 1] * 2 > k).astype(int) for k in ks}


def knn_study(n=3000):
    rng = np.random.default_rng(0)
    ks = (1, 5, 15, 40)
    acc = np.zeros((n, 4))
    for i in range(n):
        X = np.round(np.vstack([rng.normal([3.0, 3.0], 1.0, (40, 2)), rng.normal([4.5, 5.0], 1.0, (40, 2))]), 1)
        y = np.array([0] * 40 + [1] * 40)
        order = rng.permutation(80)
        X, y = X[order], y[order]
        pred = knn_all(X[:40], y[:40], X[40:], ks)
        acc[i] = [np.mean(pred[k] == y[40:]) for k in ks]
    best = acc == acc.max(1, keepdims=True)
    return {"datasets": n, "k": list(ks), "mean": [float(v) for v in acc.mean(0)],
            "best_or_tied": [float(v) for v in best.mean(0)],
            "k15_beats_k5": float(np.mean(acc[:, 2] > acc[:, 1])), "k5_beats_k15": float(np.mean(acc[:, 1] > acc[:, 2]))}


# ---- decisions
def sensor():
    p = np.linspace(0.0005, 0.9995, 20000)
    v = np.array([S.value_of_information(x, S.SENSOR, S.UTILITY) for x in p])
    useful = p[v > 1e-9]

    def change(prior):
        now = S.best_action(prior, S.UTILITY)[0]
        total = 0.0
        for a, b in S.SENSOR.values():
            if S.best_action(S.posterior(prior, a, b), S.UTILITY)[0] != now:
                total += a * prior + b * (1 - prior)
        return float(total)

    return {"useful_from": float(useful.min()), "useful_to": float(useful.max()),
            "change_probability": {str(x): change(x) for x in (0.05, 0.099, 0.101, 0.2, 0.3)}}


# ---- reward
def _q(job):
    epsilon, seed, episodes = job
    Q, returns = S.q_learning(episodes, 0.5, S.GAMMA, epsilon, np.random.default_rng(seed))
    right = [int(np.argmax(Q[s])) for s in (1, 2, 3)] == RIGHT3
    return right, float(np.abs(Q[1:4] - S.Q_STAR).max()) < 0.01, float(returns[-100:].mean())


def q_study(pool):
    def run(epsilon, seeds, episodes):
        out = pool.map(_q, [(epsilon, s, episodes) for s in range(seeds)], chunksize=10)
        return {"epsilon": epsilon, "episodes": episodes, "seeds": seeds, "optimal": float(np.mean([o[0] for o in out])),
                "q_matches": float(np.mean([o[1] for o in out])), "mean_return": float(np.mean([o[2] for o in out]))}

    return {"500": [run(e, 2000, 500) for e in (0.0, 0.1, 0.3, 0.5, 1.0)],
            "longer": [run(e, 300, n) for e in (0.1, 0.3) for n in (100, 2000, 5000)]}


def q_optimistic(epsilon=0.0, start=1.0, episodes=500):
    """Added: start every Q at 1 and act greedily."""
    Q = np.zeros((S.N_CELLS, 2))
    Q[1:4] = start
    for _ in range(episodes):
        s = S.START
        for _ in range(50):
            a = int(np.argmax(Q[s]))
            s2, r, done = S.step(s, a)
            S.q_update(Q, s, a, r, s2, done, 0.5, S.GAMMA)
            s = s2
            if done:
                break
    return {"best_actions": [int(np.argmax(Q[s])) for s in (1, 2, 3)], "Q": np.round(Q[1:4], 3).tolist()}


def _q_curve(job):
    """Whether the greedy policy is optimal after each checkpoint; same loop as the submitted q_learning."""
    epsilon, seed, episodes, every = job
    rng = np.random.default_rng(seed)
    Q = np.zeros((S.N_CELLS, 2))
    out = []
    for episode in range(1, episodes + 1):
        s = S.START
        for _ in range(50):
            a = int(rng.integers(2)) if rng.random() < epsilon else int(np.argmax(Q[s]))
            s2, r, done = S.step(s, a)
            S.q_update(Q, s, a, r, s2, done, 0.5, S.GAMMA)
            s = s2
            if done:
                break
        if episode % every == 0:
            out.append([int(np.argmax(Q[i])) for i in (1, 2, 3)] == RIGHT3)
    return out


def q_curves(pool, seeds=1000):
    return {str(e): np.mean(pool.map(_q_curve, [(e, s, 500, 10) for s in range(seeds)], chunksize=10), axis=0).tolist()
            for e in (0.1, 0.2, 0.3, 0.5)}


def policy_runs(runs, updates, K=8, alpha=1.0, seed=0, baseline=True, record=()):
    """Many copies of the submitted update at once (two routes, so one number per run: z_B - z_A)."""
    rng = np.random.default_rng(seed)
    gap = np.zeros(runs)
    snapshots, flat = {}, 0
    for u in range(1, updates + 1):
        pi = 1 / (1 + np.exp(-gap))
        a = (rng.random((runs, K)) < pi[:, None]).astype(float)
        r = (rng.random((runs, K)) < np.where(a == 1, 0.7, 0.4)).astype(float)
        flat += np.sum(r.min(1) == r.max(1))
        adv = r - r.mean(1, keepdims=True) if baseline else r
        gap = gap + 2 * alpha * np.mean(adv * (a - pi[:, None]), axis=1)
        if u in record:
            snapshots[u] = 1 / (1 + np.exp(-gap))
    return 1 / (1 + np.exp(-gap)), flat / (runs * updates), snapshots


def policy_study(runs=100_000):
    rows = []
    for name, kw in (("group of 8, group mean", {}), ("group of 8, no baseline", {"baseline": False}),
                     ("group of 2, group mean", {"K": 2}), ("group of 32, group mean", {"K": 32})):
        p, flat, _ = policy_runs(runs, 100, **kw)
        rows.append({"setting": name, "mean": float(p.mean()), "median": float(np.median(p)),
                     "p05": float(np.percentile(p, 5)), "wrong": float(np.mean(p < 0.5)),
                     "above_095": float(np.mean(p > 0.95)), "flat": float(flat)})
    return rows


def main():
    with Pool() as pool:
        out = {"ties": ties(), "alphabeta": alphabeta_order(), "mcts": mcts_study(pool), "polynomials": polynomials(),
               "slope": slope(), "knn": knn_study(), "sensor": sensor(), "q": q_study(pool), "q_curves": q_curves(pool),
               "optimistic": q_optimistic(), "policy": policy_study()}
    out["numpy"] = np.__version__
    (ROOT / "results/followups.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(main()))
