"""Follow-up checks of the submitted decision functions. Writes results/followups.json."""
import json
import math

import numpy as np

import submitted

ROOT = submitted.ROOT
S = submitted.load()
P, L, U, UF = S.P_DEMAND, S.L_FORECAST, S.U_BAKERY, S.U_FRAUD
T_STAR = float(S.threshold(UF))


def true_utility(p_cut):
    """Exact expected utility per transaction when exactly those with true fraud probability above p_cut are blocked.

    The submitted simulator draws p = u**12 with u uniform, so the integral has a closed form.
    """
    a = min(max(float(p_cut), 0.0), 1.0) ** (1 / 12)
    allow = UF[1, 0] * a ** 13 / 13 + UF[1, 1] * (a - a ** 13 / 13)
    block = UF[0, 0] * (1 - a ** 13) / 13 + UF[0, 1] * ((1 - a) - (1 - a ** 13) / 13)
    return float(allow + block)


def fraud_seeds(n_seeds=1000):
    grid = np.linspace(0, 1, 201)
    gains, best, picked_true = [], [], []
    for seed in range(n_seeds):
        s, y = S.make_transactions(seed=seed)
        values = [S.average_utility(t, s, y, UF) for t in grid]
        gains.append((S.average_utility(T_STAR, s, y, UF) - S.average_utility(0.5, s, y, UF)) * len(s))
        best.append(float(grid[int(np.argmax(values))]))
        picked_true.append(true_utility(best[-1]))
    q = lambda v: [float(x) for x in np.percentile(v, [2.5, 50, 97.5])]
    return {"seeds": n_seeds, "gain_seed0": gains[0], "gain_percentiles": q(gains), "gains": [round(g) for g in gains],
            "t_star_better": int(sum(g > 0 for g in gains)), "best_threshold_percentiles": q(best),
            "expected_gain": (true_utility(T_STAR) - true_utility(0.5)) * 10_000,
            "utility_formula": true_utility(T_STAR), "utility_picked_mean": float(np.mean(picked_true))}


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


DISTORTIONS = {"calibrated": lambda p: p,
               "overconfident": lambda p: expit(2 * logit(p)),
               "underconfident": lambda p: expit(0.5 * logit(p)),
               "scores too low": lambda p: expit(logit(p) - 2),
               "scores too high": lambda p: expit(logit(p) + 2),
               "square root of p": np.sqrt,
               "square of p": np.square}


def cut_in_p(distort, t):
    """The true probability above which a reported score exceeds t (every distortion is increasing)."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if distort(mid) > t else (mid, hi)
    return hi


def platt(scores, labels, steps=60):
    """Logistic recalibration P(fraud) = expit(a * logit(score) + b), fitted by damped Newton steps."""
    X = np.column_stack([logit(scores), np.ones(len(scores))])
    w = np.array([1.0, 0.0])
    loss = lambda v: float(np.sum(np.logaddexp(0, X @ v) - labels * (X @ v)))
    for _ in range(steps):
        pr = expit(X @ w)
        step = np.linalg.solve((X * (pr * (1 - pr))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (pr - labels))
        k = 1.0
        while loss(w - k * step) > loss(w) and k > 1e-6:
            k /= 2
        w = w - k * step
    return w


def miscalibration(n_fits=20):
    rows = []
    for name, distort in DISTORTIONS.items():
        fitted = []
        for seed in range(1000, 1000 + n_fits):
            p, y = S.make_transactions(seed=seed)
            a, b = platt(distort(p), y)
            fitted.append(true_utility(cut_in_p(lambda v: expit(a * logit(distort(v)) + b), T_STAR)))
        rows.append({"scores": name, "t_star": true_utility(cut_in_p(distort, T_STAR)),
                     "half": true_utility(cut_in_p(distort, 0.5)), "recalibrated": float(np.mean(fitted)),
                     "best": true_utility(T_STAR)})
    return rows


def symmetric(q):
    return np.full((3, 3), (1 - q) / 2) + np.eye(3) * (q - (1 - q) / 2)


def realised_value(assumed, actual):
    """Plan with the assumed forecast record, then earn under the actual one."""
    acts = S.plan_with_evidence(P, assumed, U)[1]
    earned = sum(P[s] * actual[s, j] * U[acts[j], s] for s in range(3) for j in range(len(acts)))
    return float(earned - S.best_action(P, U)[1])


def forecast_checks():
    qs = [i / 100 for i in range(34, 101)]
    curve = [{"q": q, "believed": float(S.value_of_information(P, L, U)), "right_model": float(S.value_of_information(P, symmetric(q), U)),
              "wrong_model": realised_value(L, symmetric(q))} for q in qs]
    fine = np.arange(0.34, 1.0, 0.0001)
    first = lambda f: float(next(q for q in fine if f(q)))
    return {"curve": curve,
            "voi_starts": first(lambda q: S.value_of_information(P, symmetric(q), U) > 1e-9),
            "worth_price": first(lambda q: S.value_of_information(P, symmetric(q), U) >= S.FORECAST_PRICE),
            "wrong_model_breaks_even": first(lambda q: realised_value(L, symmetric(q)) >= 0),
            "useless_but_trusted": realised_value(L, np.full((3, 3), 1 / 3))}


def prior_from_history(days=(10, 30, 100, 365), trials=20_000):
    """The belief is estimated from a finite sales history instead of being given."""
    rng = np.random.default_rng(0)
    eu_true = S.expected_utilities(P, U)
    rows = []
    for n in days:
        est = rng.multinomial(n, P, size=trials) / n
        choice = np.argmax(est @ U.T, axis=1)
        rows.append({"days": n, "bakes_200": float(np.mean(choice == 1)),
                     "mean_loss": float(np.mean(eu_true.max() - eu_true[choice]))})
    return rows


UTILITIES = {"linear": (lambda x: x, lambda y: y),
             "square root": (math.sqrt, lambda y: y * y),
             "ln (submitted)": (math.log, math.exp),
             "-1/x": (lambda x: -1 / x, lambda y: -1 / y)}


def max_price(wealth, loss, p, utility):
    u, inverse = UTILITIES[utility]
    return float(wealth - S.certainty_equivalent([wealth, wealth - loss], [1 - p, p], u, inverse))


def insurance():
    plans = []
    for name, loss, p, price in S.PLANS:
        row = {"plan": name, "loss": loss, "p": p, "price": price,
               "max_price": {u: max_price(S.WEALTH, loss, p, u) for u in UTILITIES}}
        lo, hi = loss + 1.0, 10_000_000.0
        for _ in range(200):  # richest wealth at which the ln agent still buys
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if max_price(mid, loss, p, "ln (submitted)") > price else (lo, mid)
        row["ln_buys_below_wealth"] = lo
        plans.append(row)
    return plans


def edge_cases():
    toy_scores = [0.9, 0.1]
    return {"list_labels": S.average_utility(0.5, toy_scores, [1, 0], UF),
            "array_labels": S.average_utility(0.5, np.array(toy_scores), np.array([1, 0]), UF),
            "impossible_evidence": [float(v) for v in S.posterior(P, np.zeros(3))],
            "car_voi_peak": float(S.value_of_information(np.array([10 / 490, 480 / 490]), S.L_CAM, S.U_CAR))}


def main():
    results = {"t_star": T_STAR, "fraud_seeds": fraud_seeds(), "miscalibration": miscalibration(),
               "forecast": forecast_checks(), "prior_from_history": prior_from_history(), "insurance": insurance(),
               "edge_cases": edge_cases()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/followups.json").write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    r = main()
    for key, value in r.items():
        if key == "fraud_seeds":
            value = {k: v for k, v in value.items() if k != "gains"}
        if key == "forecast":
            value = {k: v for k, v in value.items() if k != "curve"}
        print(key, value)
