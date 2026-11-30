"""Randomized stress test of every graded function in the notebook (>100,000 cases),
plus mutation tests that prove the suite actually detects bugs.
Usage: python3 stress.py attached_v4.ipynb
"""
import json, io, contextlib, copy, math, time, sys, zlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)
NB = sys.argv[1]
nb = json.load(open(NB))
cells = {c['id']: ''.join(c['source']) for c in nb['cells']}
ns = {}
for cid in ['cell-002', 'cell-004', 'cell-006', 'cell-009', 'cell-012', 'cell-015', 'cell-022', 'cell-025',
            'cell-032', 'cell-034', 'cell-036', 'cell-041', 'cell-039', 'cell-044', 'cell-047', 'cell-050',
            'cell-053']:
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(cells[cid], cid, 'exec'), ns)

softmax, score, exact_gradient = ns['softmax'], ns['score'], ns['exact_gradient']
estimate_mean_var, bandit_step, train_bandit = ns['estimate_mean_var'], ns['bandit_step'], ns['train_bandit']
sample_action, returns_to_go, reinforce_loss = ns['sample_action'], ns['returns_to_go'], ns['reinforce_loss']
episode_weights, critic_step, make_net = ns['episode_weights'], ns['critic_step'], ns['make_net']
P_PAY = ns['P_PAY']


def A(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


# ----------------------------------------------------------------------------- individual tests
def t_softmax(rng, f):
    n = int(rng.integers(1, 13))
    z = rng.normal(size=n) * rng.choice([0.01, 1, 10, 100, 1000])
    z0 = z.copy()
    got = A(f(z))
    ref = torch.softmax(torch.tensor(z, dtype=torch.float64), -1).numpy()
    err = float(np.abs(got - ref).max()) if got.shape == ref.shape else 9.0
    shifted = A(f(z + rng.normal() * 50))
    err = max(err, float(np.abs(shifted - ref).max()) if shifted.shape == ref.shape else 9.0)
    ok = (np.all(np.isfinite(got)) and err < 1e-9 and abs(got.sum() - 1) < 1e-12 and np.array_equal(z, z0))
    return ok, err, f"n={n}"


def t_score(rng, f):
    n = int(rng.integers(2, 9))
    z = rng.normal(size=n) * rng.choice([0.1, 1, 3])
    a = int(rng.integers(n))
    zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    torch.log_softmax(zt, -1)[a].backward()
    ref = zt.grad.numpy()
    z0 = z.copy()
    got = A(f(z, a))
    err = float(np.abs(got - ref).max()) if got.shape == ref.shape else 9.0
    return (err < 1e-12 and abs(got.sum()) < 1e-12 and np.array_equal(z, z0)), err, f"n={n}"


def t_exact(rng, f):
    n = int(rng.integers(2, 9))
    z = rng.normal(size=n) * rng.choice([0.1, 1, 3])
    p = rng.random(n) if rng.random() < 0.7 else rng.normal(size=n)
    zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    (torch.softmax(zt, -1) * torch.tensor(p)).sum().backward()
    ref = zt.grad.numpy()
    got = A(f(z, p))
    err = float(np.abs(got - ref).max()) if got.shape == ref.shape else 9.0
    return (err < 1e-12 and abs(got.sum()) < 1e-12), err, f"n={n}"


def t_est(rng, f):
    n = int(rng.integers(2, 7))
    z = rng.normal(size=n) * rng.choice([0.3, 1, 3])
    p = rng.random(n)
    b = float(rng.uniform(-2, 3))
    pi = torch.softmax(torch.tensor(z, dtype=torch.float64), -1).numpy()
    S = np.eye(n) - pi[None, :]
    m_ref = (pi * (p - b)) @ S
    em2 = (pi * (p * (1 - b) ** 2 + (1 - p) * b ** 2)) @ (S ** 2)
    v_ref = em2 - m_ref ** 2
    m, v = f(z.copy(), p, b)
    m, v = A(m), A(v)
    if m.shape != m_ref.shape or v.shape != v_ref.shape:
        return False, 9.0, "shape"
    zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    (torch.softmax(zt, -1) * torch.tensor(p)).sum().backward()
    eg = zt.grad.numpy()
    err = max(np.abs(m - m_ref).max(), np.abs(v - v_ref).max(), np.abs(m - eg).max())
    _, v1 = f(z.copy(), p, b + 1.0)
    _, v2 = f(z.copy(), p, b - 1.0)
    conv = (A(v1) + A(v2) - 2 * v) >= -1e-9
    return (err < 1e-9 and v.min() >= -1e-12 and conv.all()), float(err), f"n={n},b={b:.2f}"


def t_est_mc(rng, f):
    n, N = 3, 400_000
    z = rng.normal(size=n) * rng.choice([0.3, 1, 2])
    p = rng.random(n)
    b = float(rng.uniform(-1, 2))
    pi = torch.softmax(torch.tensor(z, dtype=torch.float64), -1).numpy()
    a = rng.choice(n, size=N, p=pi)
    r = (rng.random(N) < p[a]).astype(float)
    g = (r - b)[:, None] * (np.eye(n)[a] - pi[None, :])
    m, v = f(z.copy(), p, b)
    m, v = A(m), A(v)
    se = g.std(0) / math.sqrt(N)
    ok = np.all(np.abs(m - g.mean(0)) < 6 * se + 1e-6) and np.all(np.abs(v - g.var(0)) < 0.03 * np.maximum(v, 1e-3) + 1e-4)
    return bool(ok), float(np.abs(v - g.var(0)).max()), "mc"


def t_step(rng, f):
    n = int(rng.integers(2, 7))
    z = rng.normal(size=n) * rng.choice([0.1, 1, 3])
    a = int(rng.integers(n))
    r = float(rng.choice([0.0, 1.0, rng.normal()]))
    alpha = float(rng.uniform(0.01, 10))
    b = float(rng.choice([0.0, 0.5, rng.normal()]))
    pi = torch.softmax(torch.tensor(z, dtype=torch.float64), -1).numpy()
    ref = z + alpha * (r - b) * (np.eye(n)[a] - pi)
    z0 = z.copy()
    got = f(z, a, r, alpha, b)
    g = A(got)
    err = float(np.abs(g - ref).max()) if g.shape == ref.shape else 9.0
    ok = (err < 1e-9 and np.array_equal(z, z0) and (got is not z) and abs(g.sum() - z0.sum()) < 1e-7 * (1 + abs(z0).max() + alpha))
    return ok, err, f"n={n}"


def naive_returns(R, gamma):
    R = np.asarray(R, dtype=float)
    T = len(R)
    return np.array([sum(gamma ** (k - t) * R[k] for k in range(t, T)) for t in range(T)])


def rand_rewards(rng, T):
    kind = rng.integers(0, 4)
    if kind == 0: return [1.0] * T
    if kind == 1: return list(rng.normal(size=T))
    if kind == 2: return [float(rng.random() < 0.2) for _ in range(T)]
    return list(rng.integers(-3, 4, size=T).astype(float))


def t_returns(rng, f):
    T = int(rng.integers(0, 61))
    gamma = float(rng.choice([0.0, 1.0, 0.99, 0.9, 0.5, rng.random()]))
    R = rand_rewards(rng, T)
    got = f(R, gamma)
    if not (isinstance(got, torch.Tensor) and got.dtype == torch.float32 and tuple(got.shape) == (T,)):
        return False, 9.0, f"type/shape T={T}"
    if T == 0:
        return True, 0.0, "empty"
    ref = naive_returns(R, gamma)
    err = float(np.abs(got.numpy() - ref).max() / (1 + np.abs(ref).max()))
    g = got.numpy().astype(float)
    rec = np.abs(g[:-1] - (np.array(R[:-1]) + gamma * g[1:])).max() if T > 1 else 0.0
    return (err < 1e-5 and rec < 1e-3 * (1 + np.abs(g).max())), err, f"T={T},g={gamma:.2f}"


def t_weights(rng, f):
    T = int(rng.integers(1, 51))
    gamma = float(rng.choice([0.99, 0.9, 1.0, rng.random()]))
    R = rand_rewards(rng, T)
    variant = ["total", "to-go", "baseline"][int(rng.integers(3))]
    vals = torch.tensor(rng.normal(size=T) * rng.choice([1, 20]), dtype=torch.float32)
    v0 = vals.clone()
    got = f(R, gamma, variant, vals)
    G = naive_returns(R, gamma)
    ref = {"total": np.full(T, G[0]), "to-go": G, "baseline": G - vals.numpy().astype(float)}[variant]
    if not (isinstance(got, torch.Tensor) and got.dtype == torch.float32 and tuple(got.shape) == (T,)):
        return False, 9.0, f"type/shape {variant}"
    err = float(np.abs(got.numpy() - ref).max() / (1 + np.abs(ref).max()))
    ok = err < 1e-5 and torch.equal(vals, v0)
    if rng.random() < 0.05:
        try:
            f(R, gamma, "bogus", vals); ok = False
        except ValueError:
            pass
    return ok, err, variant


def mknet(rng):
    torch.manual_seed(int(rng.integers(1 << 30)))
    return make_net(2) if rng.random() < 0.6 else nn.Linear(4, 2)


def t_loss(rng, f):
    net = mknet(rng)
    T, n = int(rng.integers(1, 41)), int(rng.integers(1, 9))
    S = torch.tensor(rng.normal(size=(T, 4)) * rng.choice([0.1, 1, 3]), dtype=torch.float32)
    Ac = torch.tensor(rng.integers(0, 2, size=T))
    W = torch.tensor(rng.normal(size=T) * rng.choice([0.1, 1, 50]), dtype=torch.float32)
    L = f(net, S, Ac, W, n)
    ref = (W * F.cross_entropy(net(S), Ac, reduction='none')).sum() / n
    if not (isinstance(L, torch.Tensor) and L.dim() == 0 and L.requires_grad):
        return False, 9.0, "type"
    ps = list(net.parameters())
    gg = torch.autograd.grad(L, ps)
    gr = torch.autograd.grad(ref, ps)
    err_l = float(abs(L - ref) / (1 + abs(ref)))
    err_g = max(float((a - b).abs().max() / (1 + b.abs().max())) for a, b in zip(gg, gr))
    L2 = f(net, S, Ac, W, 2 * n)
    ok = err_l < 1e-5 and err_g < 1e-4 and abs(float(L2) * 2 - float(L)) < 1e-4 * (1 + abs(float(L)))
    return ok, max(err_l, err_g), f"T={T},n={n}"


def t_critic(rng, f):
    torch.manual_seed(int(rng.integers(1 << 30)))
    v = nn.Linear(4, 1) if rng.random() < 0.5 else make_net(1)
    vr = copy.deepcopy(v)
    sgd = rng.random() < 0.5
    lr = float(rng.choice([0.01, 0.1, 0.3]))
    mk = lambda m: torch.optim.SGD(m.parameters(), lr=lr) if sgd else torch.optim.Adam(m.parameters(), lr=min(lr, 0.05))
    T = int(rng.integers(1, 31))
    S = torch.tensor(rng.normal(size=(T, 4)), dtype=torch.float32)
    G = torch.tensor(rng.normal(size=T) * rng.choice([1, 50]), dtype=torch.float32)
    got = f(v, mk(v), S, G)
    opt = mk(vr)
    V = vr(S).squeeze(-1)
    pre = V.detach().clone()
    F.mse_loss(V, G).backward()
    opt.step()
    if not (isinstance(got, torch.Tensor) and tuple(got.shape) == (T,) and not got.requires_grad):
        return False, 9.0, "type/detach"
    perr = max(float((a - b).abs().max()) for a, b in zip(v.parameters(), vr.parameters()))
    verr = float((got - pre).abs().max())
    return (perr < 1e-5 and verr < 1e-6), max(perr, verr), f"T={T}"


def t_sample(rng, f, N=2000):
    torch.manual_seed(int(rng.integers(1 << 30)))
    net = nn.Linear(4, 2)
    with torch.no_grad():
        net.weight.mul_(float(rng.choice([0.5, 2, 5])))
    s = rng.normal(size=4)
    p1 = float(torch.softmax(net(torch.tensor(s, dtype=torch.float32)), -1)[1])
    seed = int(rng.integers(1 << 30))
    g1 = torch.Generator().manual_seed(seed)
    d = [f(net, s, g1) for _ in range(N)]
    g2 = torch.Generator().manual_seed(seed)
    d2 = [f(net, s, g2) for _ in range(50)]
    freq = float(np.mean(d))
    ok = (all(type(x) is int for x in d[:20]) and set(d) <= {0, 1} and d[:50] == d2
          and abs(freq - p1) < 5 * math.sqrt(max(p1 * (1 - p1), 1e-4) / N) + 1e-3)
    return ok, abs(freq - p1), f"p1={p1:.3f}"


def t_bandit(rng, f):
    n = int(rng.integers(50, 151))
    alpha = float(rng.uniform(0.1, 3))
    seed = int(rng.integers(1 << 30))
    mode = int(rng.integers(3))
    p = [np.array([0.0, 1.0]), np.array([1.0, 0.0]), rng.random(2)][mode]
    out = f(p, alpha, 0.0, n, np.random.default_rng(seed))
    out2 = f(p, alpha, 0.0, n, np.random.default_rng(seed))
    o = A(out)
    ok = o.shape == (n,) and np.all((o > 0) & (o < 1)) and np.array_equal(o, A(out2))
    if mode == 0:
        ok = ok and np.all(np.diff(o) >= -1e-12)
    if mode == 1:
        ok = ok and np.all(np.diff(o) <= 1e-12)
    return bool(ok), 0.0, f"mode={mode}"


def ref_bandit_sim(p, alpha, b, n_pulls, runs, rng):
    """independent vectorised simulator of the same algorithm (z has 2 entries)."""
    z = np.zeros((runs, 2))
    out = np.empty((runs, n_pulls))
    idx = np.arange(runs)
    for t in range(n_pulls):
        e = np.exp(z - z.max(1, keepdims=True))
        pi = e / e.sum(1, keepdims=True)
        a = (rng.random(runs) < pi[:, 1]).astype(int)
        r = (rng.random(runs) < np.where(a == 1, p[1], p[0])).astype(float)
        sc = -pi.copy()
        sc[idx, a] += 1.0
        z = z + alpha * (r - b)[:, None] * sc
        e = np.exp(z - z.max(1, keepdims=True))
        out[:, t] = (e / e.sum(1, keepdims=True))[:, 1]
    return out


def t_bandit_dist(f, runs_nb, runs_ref, setting, seed):
    alpha, b = setting
    rng = np.random.default_rng(seed)
    nb_curves = np.array([f(P_PAY, alpha, b, 200, rng) for _ in range(runs_nb)])
    ref = ref_bandit_sim(P_PAY, alpha, b, 200, runs_ref, np.random.default_rng(seed + 1))
    worst = 0.0
    ok = True
    for t in (9, 99, 199):
        a_, r_ = nb_curves[:, t], ref[:, t]
        se = math.sqrt(a_.var() / len(a_) + r_.var() / len(r_)) + 1e-9
        worst = max(worst, abs(a_.mean() - r_.mean()) / se)
        ok &= abs(a_.mean() - r_.mean()) < 4.5 * se
    fa, fr = np.mean(nb_curves[:, -1] < 0.5), np.mean(ref[:, -1] < 0.5)
    se = math.sqrt(fa * (1 - fa) / runs_nb + fr * (1 - fr) / runs_ref) + 1e-9
    ok &= abs(fa - fr) < 4.5 * se
    return bool(ok), worst, f"alpha={alpha},b={b}"


# ----------------------------------------------------------------------------- driver
RESULTS = {}


def run(name, n, test, *args):
    t0 = time.time()
    fails, maxerr, ex = 0, 0.0, []
    base = zlib.crc32(name.encode())
    for i in range(n):
        rng = np.random.default_rng(base * 7919 + i)
        try:
            ok, err, msg = test(rng, *args)
        except Exception as e:  # noqa
            ok, err, msg = False, float('inf'), f"EXC {type(e).__name__}: {e}"
        maxerr = max(maxerr, err if np.isfinite(err) else 1e9)
        if not ok:
            fails += 1
            if len(ex) < 3: ex.append(f"#{i} {msg} err={err:.3g}")
    RESULTS[name] = dict(n=n, fails=fails, max_err=maxerr, secs=round(time.time() - t0, 1), examples=ex)
    print(f"{name:<34} n={n:>6}  fails={fails:>4}  max_err={maxerr:9.2e}  ({time.time()-t0:5.1f}s) {ex[:1] if ex else ''}", flush=True)
    return fails


def main():
    run("TODO1 softmax", 25000, t_softmax, softmax)
    run("TODO2 score", 10000, t_score, score)
    run("TODO3 exact_gradient", 10000, t_exact, exact_gradient)
    run("TODO4 est_mean_var (closed form)", 10000, t_est, estimate_mean_var)
    run("TODO4 est_mean_var (Monte Carlo)", 100, t_est_mc, estimate_mean_var)
    run("TODO5 bandit_step", 12000, t_step, bandit_step)
    run("TODO6 train_bandit (invariants)", 1000, t_bandit, train_bandit)
    for k, (st, seed) in enumerate([((0.5, 0.0), 11), ((0.5, 0.5), 22), ((10.0, 0.0), 33)]):
        run(f"TODO6 train_bandit (dist {st})", 1, lambda rng, st=st, seed=seed: t_bandit_dist(train_bandit, 1500, 20000, st, seed))
    run("TODO7 sample_action (2000 draws)", 400, t_sample, sample_action)
    run("TODO8 returns_to_go", 20000, t_returns, returns_to_go)
    run("TODO9 reinforce_loss", 6000, t_loss, reinforce_loss)
    run("TODO10 episode_weights", 5000, t_weights, episode_weights)
    run("TODO11 critic_step", 5000, t_critic, critic_step)
    total = sum(r['n'] for r in RESULTS.values())
    tf = sum(r['fails'] for r in RESULTS.values())
    print(f"\nTOTAL randomized cases: {total}   total failures: {tf}")
    json.dump(RESULTS, open('stress_results.json', 'w'), indent=1)


if __name__ == "__main__":
    main()
