"""Follow-up checks of the submitted MDP and learning code, over many seeds. Writes results/followups.json."""
import json
from multiprocessing import Pool

import numpy as np

import submitted

ROOT = submitted.ROOT
S = submitted.load()
G, START = S.GAMMA, S.index(S.START)
V_STAR = S.value_iteration(S.P, S.R, G)[0]
PI_STAR = S.greedy_policy(S.q_from_v(S.P, S.R, V_STAR, G))
V_RANDOM = S.policy_evaluation(S.P, S.R, S.pi_random, G)
OFFSET = 10_000  # the agent's seed is never the environment's seed


def agent_rng(seed, shared=False):
    return np.random.default_rng(seed if shared else seed + OFFSET)


ALPHAS = ["0.01", "0.05", "0.2", "1/N(s)", "10/(10+N(s))"]


def learned_value(Q):
    return float(S.policy_evaluation(S.P, S.R, S.greedy_policy(Q), G)[START])


def run_q(job):
    epsilon, seed = job
    Q, returns = S.q_learning(S.LedgeWorld(S.SLIP, seed), 5000, 0.1, G, epsilon, agent_rng(seed))
    differ = [int(np.argmax(Q[s]) != np.argmax(PI_STAR[s])) for s in S.LIVE]
    return {"value": learned_value(Q), "late": float(returns[-1000:].mean()), "differ": differ,
            "learned_anything": bool(np.any(Q != 0))}


def run_pair(seed):
    out = {}
    for name, algorithm in [("Q-learning", S.q_learning), ("SARSA", S.sarsa)]:
        Q, returns = algorithm(S.LedgeWorld(S.SLIP, seed), 3000, 0.1, G, 0.1, agent_rng(seed))
        out[name] = {"late": float(returns[-500:].mean()), "value": learned_value(Q)}
    return out


def td_run(job):
    """TD(0) on the random policy with the submitted update; the step size may depend on the visit count."""
    name, seed, shared = job
    env, rng = S.LedgeWorld(S.SLIP, seed), agent_rng(seed, shared)
    V, visits, errors = np.zeros(S.N_STATES), np.zeros(S.N_STATES), []
    late = 0.0
    for episode in range(1, 3001):
        s = env.reset()
        for _ in range(S.MAX_STEPS):
            a = int(rng.choice(S.N_ACTIONS, p=S.pi_random[s]))
            s_next, r, done = env.step(a)
            visits[s] += 1
            alpha = 1 / visits[s] if name == "1/N(s)" else 10 / (10 + visits[s]) if name.startswith("10") else float(name)
            S.td_update(V, s, r, s_next, done, alpha, G)
            s = s_next
            if done:
                break
        if episode in (30, 300, 3000):
            errors.append(float(np.sqrt(np.mean((V[S.LIVE] - V_RANDOM[S.LIVE]) ** 2))))
        if episode > 1500:
            late += V[START] / 1500
    return errors + [float(late)]


def crossing(f, lo, hi):
    """Bisection for the point where the boolean f changes."""
    left = f(lo)
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) == left else (lo, mid)
    return (lo + hi) / 2


def best_action_at(cell, slip, gamma):
    P, R = S.build_model(slip)
    V = S.value_iteration(P, R, gamma, tol=1e-12)[0]
    return int(np.argmax(S.q_from_v(P, R, V, gamma)[S.index(cell)]))


def crossovers():
    out = {"slip_up_beats_right_at_S": crossing(lambda x: best_action_at(S.START, x, G) == 0, 0.0, 0.2)}
    for cell in [(1, 2), (1, 3)]:
        out[f"gamma_up_beats_right_at_{cell[0]}{cell[1]}"] = crossing(lambda g: best_action_at(cell, S.SLIP, g) == 0, 0.9, 0.99)
    return out


def never_explores():
    """With epsilon 0 and Q = 0 the robot always tries up. Chance that an episode of at most
    MAX_STEPS steps still reaches the dock through a chain of sideways slips."""
    up = np.zeros((S.N_STATES, S.N_ACTIONS))
    up[:, 0] = 1.0
    P_pi = np.sum(up[:, :, None] * S.P, axis=1)
    where, p = np.zeros(S.N_STATES), 0.0
    where[START] = 1.0
    for _ in range(S.MAX_STEPS):
        where = where @ P_pi
        p += where[S.index(S.DOCK)]
        where[[S.index(c) for c in S.CELLS if S.is_terminal(c)]] = 0.0
    return {"per_episode": float(p), "in_5000_episodes": float(1 - (1 - p) ** 5000)}


def rollout(job):
    """Step the course's environment with the random policy and count slips for each intended action."""
    shared, steps = job
    env, rng = S.LedgeWorld(S.SLIP, 2), agent_rng(2, shared)
    tried, slipped = np.zeros(4), np.zeros(4)
    s = env.reset()
    for _ in range(steps):
        a = int(rng.choice(S.N_ACTIONS, p=S.pi_random[s]))
        state = env._rng.bit_generator.state
        u = env._rng.random()
        env._rng.bit_generator.state = state  # peek at the number the step is about to use
        s_next, _, done = env.step(a)
        tried[a] += 1
        slipped[a] += u >= 1 - S.SLIP
        s = env.reset() if done else s_next
    return (slipped / tried).tolist()


def coupled_value():
    """Exact value of the random policy in the world the shared-seed TD cells actually simulate:
    one number u picks the action (quarters of [0, 1)) and then decides the slip, so only 'left' slips."""
    P = np.zeros_like(S.P)
    for a in range(4):
        lo, hi = a / 4, (a + 1) / 4
        cuts = {a: (0.0, 1 - S.SLIP), S.PERPENDICULAR[a][0]: (1 - S.SLIP, 1 - S.SLIP / 2),
                S.PERPENDICULAR[a][1]: (1 - S.SLIP / 2, 1.0)}
        for actual, (x, y) in cuts.items():
            share = max(0.0, min(hi, y) - max(lo, x)) / 0.25
            for s in S.LIVE:
                P[s, a, S.index(S.move(S.CELLS[s], actual))] += share
    return float(S.policy_evaluation(P, S.R, S.pi_random, G)[START])


def mc_run(job):
    seed, shared = job
    env, rng, returns = S.LedgeWorld(S.SLIP, seed), agent_rng(seed, shared), []
    for _ in range(5000):
        env.reset()
        rewards = []
        for _ in range(S.MAX_STEPS):
            _, r, done = env.step(int(rng.integers(S.N_ACTIONS)))
            rewards.append(r)
            if done:
                break
        returns.append(S.discounted_return(rewards, G))
    return float(np.mean(returns))


def summarise(runs):
    values = np.array([r["value"] for r in runs])
    return {"runs": len(runs), "reach_best_route": float(np.mean(values > 0.5415)), "worst_value": float(values.min()),
            "mean_value": float(values.mean()), "mean_late_return": float(np.mean([r["late"] for r in runs])),
            "match_everywhere": float(np.mean([not any(r["differ"]) for r in runs])),
            "differ_by_cell": [float(np.mean([r["differ"][i] for r in runs])) for i in range(len(S.LIVE))],
            "learned_anything": int(sum(r["learned_anything"] for r in runs)), "values": [round(float(v), 4) for v in values]}


def main():
    with Pool(2) as pool:
        exploration = {}
        for epsilon, n in [(0.0, 40), (0.05, 200), (0.1, 200), (0.3, 200), (1.0, 200)]:
            exploration[str(epsilon)] = summarise(pool.map(run_q, [(epsilon, seed) for seed in range(n)]))
            print("epsilon", epsilon, "done", flush=True)
        pairs = pool.map(run_pair, range(200))
        print("sarsa done", flush=True)
        steps, shared_steps = {}, {}
        for name in ALPHAS:
            for shared, out in [(False, steps), (True, shared_steps)]:
                if shared and name not in ("0.01", "0.05", "0.2"):
                    continue
                runs = np.array(pool.map(td_run, [(name, seed, shared) for seed in range(100)]))
                out[name] = {"mean": runs[:, :3].mean(axis=0).tolist(), "sd_at_3000": float(runs[:, 2].std()),
                             "late_V_S": float(runs[:, 3].mean()), "runs_at_3000": runs[:, 2].round(4).tolist()}
            print("step size", name, "done", flush=True)
        coupling = {"slip_rate_shared": rollout((True, 200_000)), "slip_rate_separate": rollout((False, 200_000)),
                    "coupled_world_value": coupled_value(), "true_value": float(V_RANDOM[START]),
                    "td_shared": shared_steps,
                    "mc_shared": pool.map(mc_run, [(seed, True) for seed in range(40)]),
                    "mc_separate": pool.map(mc_run, [(seed, False) for seed in range(40)])}
    gap = np.array([p["Q-learning"]["late"] - p["SARSA"]["late"] for p in pairs])
    half = 1.96 * gap.std(ddof=1) / np.sqrt(len(gap))
    sarsa = {"seeds": len(pairs), "mean_gap": float(gap.mean()), "ci95": [float(gap.mean() - half), float(gap.mean() + half)],
             "late": {k: float(np.mean([p[k]["late"] for p in pairs])) for k in ("Q-learning", "SARSA")},
             "value": {k: float(np.mean([p[k]["value"] for p in pairs])) for k in ("Q-learning", "SARSA")},
             "gaps": gap.round(4).tolist()}
    results = {"v_star": float(V_STAR[START]), "exploration": exploration, "sarsa": sarsa, "step_sizes": steps, "coupling": coupling,
               "crossovers": crossovers(), "never_explores": never_explores()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/followups.json").write_text(json.dumps(results, indent=1))
    for key in ("crossovers", "never_explores"):
        print(key, results[key])
    for e, r in exploration.items():
        print("eps", e, {k: v for k, v in r.items() if k != "values"})
    print("sarsa", {k: v for k, v in sarsa.items() if k != "gaps"})
    for n, r in steps.items():
        print(n, r["mean"], r["sd_at_3000"], r["late_V_S"])
    for k, v in coupling.items():
        print(k, {n: (r["mean"], r["late_V_S"]) for n, r in v.items()} if k == "td_shared" else (float(np.mean(v)), float(np.std(v))) if k.startswith("mc_") else v)


if __name__ == "__main__":
    main()
