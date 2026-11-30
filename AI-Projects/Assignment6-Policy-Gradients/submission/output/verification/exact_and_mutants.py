import sys, math, copy, io, contextlib
import numpy as np, torch, torch.nn as nn
sys.argv = ['x', '../../notebook/policy_gradients_completed.ipynb']
import stress as S
ns = S.ns

# =============================================================== 1. exact enumeration of the policy gradient
H = 3


def enum_trajectories():
    out = []

    def rec(pos, t, penv, St, At, Rt):
        if t == H:
            out.append((penv, St, At, Rt)); return
        s = [float(pos), float(t), float(pos * pos), 0.5]
        for a in (0, 1):
            m = 1 if a == 1 else -1
            for newpos, pt in ((pos + m, 0.7), (pos, 0.3)):
                r = newpos - 0.3 * t + 0.5 * a
                St2, At2, Rt2 = St + [s], At + [a], Rt + [r]
                if abs(newpos) >= 2:
                    out.append((penv * pt, St2, At2, Rt2))
                else:
                    rec(newpos, t + 1, penv * pt, St2, At2, Rt2)
    rec(0, 0, 1.0, [], [], [])
    return out


TRAJ = enum_trajectories()
print(f"MDP: {len(TRAJ)} distinct (state,action,transition) trajectories, "
      f"lengths {sorted(set(len(t[1]) for t in TRAJ))}")
rl, ew, rtg = ns['reinforce_loss'], ns['episode_weights'], ns['returns_to_go']


def disc_return(R, gamma):
    return sum(gamma ** k * r for k, r in enumerate(R))


def exact_vs_estimator(net, gamma, mode, c_v, c_act=0.0):
    """Returns (max |E[estimator] - grad J|, scale). Estimator = notebook's loss with the chosen weights."""
    params = list(net.parameters())
    # exact gradient of J by autograd through the enumeration
    J = 0.0
    psum = 0.0
    for penv, St, At, Rt in TRAJ:
        Sx = torch.tensor(St, dtype=torch.float64)
        lp = torch.log_softmax(net(Sx), -1)[torch.arange(len(At)), torch.tensor(At)].sum()
        P = penv * torch.exp(lp)
        J = J + P * disc_return(Rt, gamma)
        psum += float(P)
    assert abs(psum - 1) < 1e-9, psum          # probabilities of all trajectories sum to 1
    gJ = torch.autograd.grad(J, params)
    # expected sampled gradient = sum_traj P(traj) * (-grad of the notebook's surrogate loss with n=1)
    acc = [torch.zeros_like(p) for p in params]
    for penv, St, At, Rt in TRAJ:
        Sx = torch.tensor(St, dtype=torch.float64)
        Ax = torch.tensor(At)
        with torch.no_grad():
            P = penv * float(torch.exp(torch.log_softmax(net(Sx), -1)[torch.arange(len(At)), Ax].sum()))
            Vs = torch.tanh(Sx @ c_v) * 5.0
        if mode in ("total", "to-go"):
            W = ew(Rt, gamma, mode)
        elif mode == "baseline":
            W = ew(Rt, gamma, "baseline", Vs)
        elif mode == "to-go*gamma^t":
            W = ew(Rt, gamma, "to-go") * torch.tensor([gamma ** t for t in range(len(Rt))], dtype=torch.float32)
        elif mode == "baseline*gamma^t":
            W = ew(Rt, gamma, "baseline", Vs) * torch.tensor([gamma ** t for t in range(len(Rt))], dtype=torch.float32)
        elif mode == "ACTION-dependent baseline (negative control)":
            W = ew(Rt, gamma, "baseline", c_act * Ax.double())
        L = rl(net, Sx, Ax, W.double(), 1)
        g = torch.autograd.grad(L, params)
        for a_, g_ in zip(acc, g):
            a_ -= P * g_
    err = max(float((a_ - b_).abs().max()) for a_, b_ in zip(acc, gJ))
    scale = max(float(b_.abs().max()) for b_ in gJ)
    return err, scale


def exact_suite(n_theta=40):
    rows = {}
    for k in range(n_theta):
        torch.manual_seed(1000 + k)
        net = ns['make_net'](2).double()
        with torch.no_grad():
            for p in net.parameters():
                p.mul_(float(np.random.default_rng(k).choice([0.5, 1.0, 2.0])))
        c_v = torch.tensor(np.random.default_rng(k).normal(size=4), dtype=torch.float64)
        for gamma, modes in ((1.0, ["total", "to-go", "baseline"]),
                             (0.9, ["total", "to-go*gamma^t", "baseline*gamma^t", "to-go", "baseline",
                                    "ACTION-dependent baseline (negative control)"])):
            for mode in modes:
                err, scale = exact_vs_estimator(net, gamma, mode, c_v, c_act=3.0)
                rows.setdefault((gamma, mode), []).append(err / scale)
    return rows


rows = exact_suite()
print("\n=== expected REINFORCE gradient vs exact grad J (relative error, max over 40 random networks) ===")
for (gamma, mode), errs in rows.items():
    print(f"gamma={gamma:<4} {mode:<46} max rel err = {max(errs):9.2e}   (min {min(errs):.1e})")

# =============================================================== 2. mutation testing of the stress suite
softmax, score = ns['softmax'], ns['score']
exact_gradient, estimate_mean_var, bandit_step = ns['exact_gradient'], ns['estimate_mean_var'], ns['bandit_step']
returns_to_go, episode_weights, reinforce_loss, critic_step = ns['returns_to_go'], ns['episode_weights'], ns['reinforce_loss'], ns['critic_step']
sample_action, train_bandit = ns['sample_action'], ns['train_bandit']


def m_softmax(z): e = np.exp(z); return e / e.sum()                                  # no max-subtraction
def m_score(z, a): return softmax(z) - np.eye(len(z))[a]                              # wrong sign
def m_exact(z, p): pi = softmax(z); return pi * (p - 0.5)                             # hard-coded J
def m_est(z, p, b): m, v = estimate_mean_var(z, p, 0.0); return m, v                  # ignores baseline
def m_step(z, a, r, alpha, b): z += alpha * (r - b) * score(z, a); return z           # in-place
def m_step2(z, a, r, alpha, b): return z + alpha * r * score(z, a)                     # forgets b
def m_returns(R, g):
    out, G = [], 0.0
    for r in R: G = r + g * G; out.append(G)                                           # forward, not backward
    return torch.tensor(out, dtype=torch.float32)
def m_returns2(R, g): return torch.tensor(np.cumsum(R[::-1])[::-1].copy(), dtype=torch.float32)   # ignores gamma
def m_weights(R, g, v, vals=None):
    G = returns_to_go(R, g)
    return torch.full_like(G, float(G[-1])) if v == "total" else (G if v == "to-go" else G - vals)  # G_T not G_0
def m_weights2(R, g, v, vals=None):
    G = returns_to_go(R, g)
    return torch.full_like(G, float(G[0])) if v == "total" else (G if v == "to-go" else G + vals)    # + instead of -
def m_loss(net, S_, A_, W, n):                                                         # missing minus
    lp = torch.log_softmax(net(S_), -1)[torch.arange(len(A_)), A_]; return (W * lp).sum() / n
def m_loss2(net, S_, A_, W, n):                                                        # divides by T
    lp = torch.log_softmax(net(S_), -1)[torch.arange(len(A_)), A_]; return -(W * lp).sum() / len(A_)
def m_loss3(net, S_, A_, W, n):                                                        # log(softmax) over wrong dim -> uses prob not log-prob
    p = torch.softmax(net(S_), -1)[torch.arange(len(A_)), A_]; return -(W * p).sum() / n
def m_critic(value, opt_v, S_, G):                                                     # returns non-detached
    V = value(S_).squeeze(-1); loss = ((V - G) ** 2).mean(); opt_v.zero_grad(); loss.backward(); opt_v.step(); return V
def m_critic2(value, opt_v, S_, G):                                                    # sum instead of mean
    V = value(S_).squeeze(-1); loss = ((V - G) ** 2).sum(); opt_v.zero_grad(); loss.backward(); opt_v.step(); return V.detach()
def m_critic3(value, opt_v, S_, G):                                                    # returns values AFTER the step
    V = value(S_).squeeze(-1); loss = ((V - G) ** 2).mean(); opt_v.zero_grad(); loss.backward(); opt_v.step(); return value(S_).squeeze(-1).detach()
def m_sample(net, s, gen):                                                             # argmax instead of sampling
    with torch.no_grad(): return int(torch.argmax(net(torch.as_tensor(s, dtype=torch.float32))))
def m_sample2(net, s, gen):                                                            # sample from logits-as-probs (no softmax)
    with torch.no_grad():
        lg = net(torch.as_tensor(s, dtype=torch.float32)).abs() + 1e-3; return int(torch.multinomial(lg, 1, generator=gen).item())
def m_bandit(p, alpha, b, n, rng):                                                     # arm drawn uniformly
    z = np.zeros(len(p)); out = []
    for _ in range(n):
        a = int(rng.integers(len(p))); r = 1.0 if rng.random() < p[a] else 0.0
        z = bandit_step(z, a, r, alpha, b); out.append(softmax(z)[1])
    return np.array(out)
def m_bandit2(p, alpha, b, n, rng):                                                    # greedy arm instead of sampling
    z = np.zeros(len(p)); out = []
    for _ in range(n):
        a = int(np.argmax(softmax(z) + 1e-9 * rng.random(len(p)))); r = 1.0 if rng.random() < p[a] else 0.0
        z = bandit_step(z, a, r, alpha, b); out.append(softmax(z)[1])
    return np.array(out)


MUTANTS = [
    ("softmax: no max-subtraction", S.t_softmax, m_softmax, 400),
    ("score: wrong sign", S.t_score, m_score, 100),
    ("exact_gradient: hard-coded J=0.5", S.t_exact, m_exact, 100),
    ("est_mean_var: ignores baseline", S.t_est, m_est, 100),
    ("bandit_step: in-place update", S.t_step, m_step, 100),
    ("bandit_step: forgets baseline", S.t_step, m_step2, 100),
    ("returns_to_go: forward recursion", S.t_returns, m_returns, 200),
    ("returns_to_go: ignores gamma", S.t_returns, m_returns2, 200),
    ("episode_weights: G_T instead of G_0", S.t_weights, m_weights, 200),
    ("episode_weights: G+V instead of G-V", S.t_weights, m_weights2, 200),
    ("reinforce_loss: missing minus", S.t_loss, m_loss, 100),
    ("reinforce_loss: divides by T not n", S.t_loss, m_loss2, 100),
    ("reinforce_loss: prob instead of log-prob", S.t_loss, m_loss3, 100),
    ("critic_step: returns non-detached V", S.t_critic, m_critic, 100),
    ("critic_step: sum instead of mean", S.t_critic, m_critic2, 100),
    ("critic_step: returns post-step values", S.t_critic, m_critic3, 100),
    ("sample_action: argmax", S.t_sample, m_sample, 50),
    ("sample_action: no softmax", S.t_sample, m_sample2, 50),
]
print("\n=== mutation testing: every deliberately broken version must be caught ===")
caught_all = True
for name, test, fn, n in MUTANTS:
    S.RESULTS.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        S.run("m", n, test, fn)
    f = S.RESULTS["m"]["fails"]
    caught_all &= f > 0
    print(f"  {'CAUGHT ' if f else 'MISSED!'} {name:<44} {f}/{n} cases flagged")
for name, fn in (("train_bandit: uniform arm choice", m_bandit), ("train_bandit: greedy arm choice", m_bandit2)):
    with contextlib.redirect_stdout(io.StringIO()):
        ok, worst, _ = S.t_bandit_dist(fn, 600, 20000, (0.5, 0.0), 11)
    caught_all &= (not ok)
    print(f"  {'CAUGHT ' if not ok else 'MISSED!'} {name:<44} distribution test z-score {worst:.1f}")
print("ALL MUTANTS CAUGHT" if caught_all else "SOME MUTANTS MISSED")
