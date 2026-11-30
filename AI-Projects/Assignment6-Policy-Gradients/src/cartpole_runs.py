"""CartPole over many seeds. Writes results/cartpole.json (about 20 minutes on 2 cores).

'total', 'to-go' and 'baseline' call the submitted train_reinforce unchanged. Two extra
variants use the same loop and the submitted functions, changing only the weights:
'batch-mean'  reward-to-go minus the mean reward-to-go of the 5 episodes (no critic)
'discounted'  reward-to-go times gamma**t (the factor the notebook drops)
"""
import json
from multiprocessing import Pool

import numpy as np
import torch

import submitted

ROOT = submitted.ROOT
S = submitted.load()
PLAN = {"total": 50, "to-go": 50, "baseline": 50, "batch-mean": 50, "discounted": 30}


def train_extra(variant, seed, n_updates=S.N_UPDATES):
    torch.manual_seed(seed)
    env, gen = S.CartPole(seed=seed), torch.Generator().manual_seed(seed)
    policy, _ = S.make_net(2), S.make_net(1)
    opt = torch.optim.Adam(policy.parameters(), lr=0.01)
    lengths, w_mean, w_std, w_rms = [], [], [], []
    for _ in range(n_updates):
        batch = [S.run_episode(env, policy, gen) for _ in range(S.N_EPISODES)]
        weights = [S.returns_to_go(r, S.GAMMA) for _, _, r in batch]
        if variant == "batch-mean":
            mean = torch.cat(weights).mean()
            weights = [w - mean for w in weights]
        elif variant == "discounted":
            weights = [w * S.GAMMA ** torch.arange(len(w), dtype=torch.float32) for w in weights]
        elif variant != "to-go":
            raise ValueError(variant)
        states, actions, W = (torch.cat([e[0] for e in batch]), torch.cat([e[1] for e in batch]), torch.cat(weights))
        loss = S.reinforce_loss(policy, states, actions, W, S.N_EPISODES)
        opt.zero_grad()
        loss.backward()
        opt.step()
        lengths.append([len(e[2]) for e in batch])
        w_mean.append(float(W.mean()))
        w_std.append(float(W.std()))
        w_rms.append(float(W.pow(2).mean().sqrt()))
    return policy, None, {"lengths": np.array(lengths), "w_mean": np.array(w_mean), "w_std": np.array(w_std),
                          "w_rms": np.array(w_rms)}


def greedy_length(policy, episodes=20):
    """Mean length when the final policy always takes its most likely action."""
    env, total = S.CartPole(seed=12345), 0
    for _ in range(episodes):
        state, done = env.reset(), False
        while not done:
            with torch.no_grad():
                action = int(policy(torch.as_tensor(state, dtype=torch.float32)).argmax())
            state, _, terminated, truncated = env.step(action)
            total += 1
            done = terminated or truncated
    return total / episodes


def one(job):
    variant, seed = job
    torch.set_num_threads(1)
    train = S.train_reinforce if variant in S.VARIANTS else train_extra
    policy, _, h = train(variant, seed)
    per_update = h["lengths"].mean(axis=1)
    return {"variant": variant, "seed": seed, "curve": per_update.round(1).tolist(),
            "last50": float(h["lengths"][-10:].mean()), "best_window": float(max(
                per_update[i:i + 10].mean() for i in range(len(per_update) - 9))),
            "greedy": greedy_length(policy), "w_mean": float(h["w_mean"][-10:].mean()),
            "w_std": float(h["w_std"][-10:].mean()), "w_rms": float(h["w_rms"][-10:].mean())}


def main():
    jobs = [(v, s) for s in range(max(PLAN.values())) for v, n in PLAN.items() if s < n]
    runs = []
    with Pool(2) as pool:
        for i, run in enumerate(pool.imap_unordered(one, jobs), 1):
            runs.append(run)
            if i % 20 == 0:
                print(i, "of", len(jobs), flush=True)
    runs.sort(key=lambda r: (list(PLAN).index(r["variant"]), r["seed"]))
    (ROOT / "results/cartpole.json").write_text(json.dumps({"torch": torch.__version__, "numpy": np.__version__, "runs": runs}))
    print("done")


if __name__ == "__main__":
    main()
