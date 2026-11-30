"""Bandit follow-ups (exact where possible, otherwise many simulated runs). Writes results/followups.json."""
import itertools
import json

import numpy as np

import submitted

ROOT = submitted.ROOT
S = submitted.load()
P = S.P_PAY


def logits(pi_b):
    return np.array([0.0, np.log(pi_b / (1 - pi_b))])


def best_constant_baseline(pi_b):
    """The b that minimises Var[g_A] + Var[g_B]: for two arms, each arm's pay rate weighted by the OTHER arm's probability."""
    return float(pi_b * P[0] + (1 - pi_b) * P[1])


def variance(pi_b, b):
    return float(S.estimate_mean_var(logits(pi_b), P, b)[1][1])


def baseline_table():
    rows = []
    for pi_b in (0.5, 0.7, 0.9, 0.99):
        J = float(S.softmax(logits(pi_b)) @ P)
        best = best_constant_baseline(pi_b)
        rows.append({"pi_B": pi_b, "J": J, "best_b": best, "var_0": variance(pi_b, 0.0), "var_J": variance(pi_b, J),
                     "var_best": variance(pi_b, best)})
    return rows


def simulate(alpha, baseline, runs, pulls, seed=0, record=()):
    """The submitted update, vectorised over many runs. baseline: a number, 'J' or 'best' (both need the pay rates)."""
    rng = np.random.default_rng(seed)
    gap = np.zeros(runs)  # z_B - z_A
    out = {}
    for t in range(1, pulls + 1):
        pi_b = 0.5 * (1 + np.tanh(gap / 2))
        b = (pi_b * P[1] + (1 - pi_b) * P[0] if baseline == "J"
             else pi_b * P[0] + (1 - pi_b) * P[1] if baseline == "best" else baseline)
        arm = (rng.random(runs) < pi_b).astype(int)
        reward = (rng.random(runs) < P[arm]).astype(float)
        gap += 2 * alpha * (reward - b) * (arm - pi_b)  # z_B moves by alpha (r-b)(a-pi_B), z_A by the opposite
        if t in record or t == pulls:
            out[t] = 0.5 * (1 + np.tanh(gap / 2))
    return out


def learners():
    rows = []
    for name, b in [("b = 0", 0.0), ("b = 0.5", 0.5), ("b = J", "J"), ("b = best", "best")]:
        out = simulate(0.5, b, 100_000, 1000, record=(100, 200))
        rows.append({"baseline": name, **{f"mean_{t}": float(out[t].mean()) for t in (100, 200, 1000)},
                     **{f"wrong_{t}": float(np.mean(out[t] < 0.5)) for t in (200, 1000)}})
    return rows


def step_sizes():
    rows = []
    for alpha in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
        row = {"alpha": alpha}
        for key, b in (("b0", 0.0), ("b05", 0.5)):
            out = simulate(alpha, b, 100_000, 200)[200]
            row[f"{key}_mean"], row[f"{key}_wrong"] = float(out.mean()), float(np.mean(out < 0.5))
        rows.append(row)
    return rows


def recovery():
    """alpha 10, b 0: of the runs that prefer A after 20 pulls, how many prefer B after 200 or 2000?"""
    out = simulate(10.0, 0.0, 400_000, 2000, record=(20, 200))
    stuck = out[20] < 0.5
    return {"on_A_at_20": float(stuck.mean()), "recovered_by_200": float(np.mean(out[200][stuck] > 0.5)),
            "recovered_by_2000": float(np.mean(out[2000][stuck] > 0.5))}


def group_baseline(pi_b=0.5, K=4):
    """Expected weighted score over all 4**K groups, as a fraction of the exact gradient."""
    z = logits(pi_b)
    pi = S.softmax(z)
    outcomes = [(a, r, pi[a] * (P[a] if r else 1 - P[a])) for a in (0, 1) for r in (1.0, 0.0)]
    totals = {"group mean": 0.0, "leave one out": 0.0}
    for group in itertools.product(outcomes, repeat=K):
        prob = np.prod([o[2] for o in group])
        r = np.array([o[1] for o in group])
        score = S.score(z, group[0][0])[1]
        totals["group mean"] += prob * (r[0] - r.mean()) * score
        totals["leave one out"] += prob * (r[0] - r[1:].mean()) * score
    exact = S.exact_gradient(z, P)[1]
    return {k: float(v / exact) for k, v in totals.items()}


def main():
    results = {"baseline_table": baseline_table(), "learners": learners(), "step_sizes": step_sizes(),
               "recovery": recovery(), "group": {f"{p}": group_baseline(p) for p in (0.5, 0.9)}}
    (ROOT / "results/followups.json").write_text(json.dumps(results, indent=1))
    for key, value in results.items():
        print(key)
        for row in value if isinstance(value, list) else [value]:
            print("  ", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
