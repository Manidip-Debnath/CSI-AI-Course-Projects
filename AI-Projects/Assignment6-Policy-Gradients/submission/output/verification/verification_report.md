# Verification report for notebook/policy_gradients_completed.ipynb

## Verdict
No code errors found. 104,503 randomized cases + exact-gradient enumeration + 20 injected bugs (all caught).
One environmental red flag (CartPole numbers depend on the PyTorch build), fixed by a note in v5.

## 1. Structural checks
| Check | Result |
|---|---|
| Cells / sources identical to my v4 | yes (66 cells) |
| Execution counts 1..34 in order (Restart & Run All) | yes |
| Leftover `...` / `# TODO` placeholders | 0 |
| All 11 test cells print ✅, 0 error outputs | yes |
| Fresh top-to-bottom re-run (new kernel) | 0 errors, 11/11 tests pass |

## 2. Randomized stress test (104,503 cases)
| Function | Cases | Failures | Max error | Reference used |
|---|---|---|---|---|
| TODO1 softmax (scales 0.01..1000, n=1..12) | 25,000 | 0 | 7e-15 | torch float64 softmax, shift invariance |
| TODO2 score | 10,000 | 0 | 4e-16 | autograd of log_softmax |
| TODO3 exact_gradient | 10,000 | 0 | 4e-16 | autograd of J(z) |
| TODO4 estimate_mean_var (closed form) | 10,000 | 0 | 9e-16 | closed form + autograd + convexity in b |
| TODO4 estimate_mean_var (Monte Carlo, 400k samples) | 100 | 1* | 1.7e-3 | simulation |
| TODO5 bandit_step | 12,000 | 0 | 4e-15 | formula; no in-place mutation |
| TODO6 train_bandit invariants | 1,000 | 0 | 0 | monotonicity, shape, seed reproducibility |
| TODO6 train_bandit distribution (3 settings) | 3 | 0 | z<=2 | independent vectorized simulator |
| TODO7 sample_action (2000 draws each) | 400 | 0 | 2.9e-2 (5-sigma bound) | softmax probabilities, int type, seed repro |
| TODO8 returns_to_go (T=0..60, gamma 0..1) | 20,000 | 0 | 5e-8 | naive O(T^2) sum + recursion identity |
| TODO9 reinforce_loss | 6,000 | 0 | <1e-5 | cross_entropy loss and parameter gradients, scaling in n |
| TODO10 episode_weights | 5,000 | 0 | 9e-8 | formulas; inputs not mutated; bad variant raises |
| TODO11 critic_step | 5,000 | 0 | <1e-5 | deep-copied critic, SGD and Adam |

*Monte Carlo case #78 is a test-tolerance false alarm: the notebook matches the closed form to 1e-18, and the
simulation gap shrank from 1.6e-4 (400k samples) to 2.5e-5 (16M samples).

## 3. Exact enumeration of the whole REINFORCE pipeline (58 trajectories, 40 random networks)
| gamma | weights | max relative error vs exact grad J |
|---|---|---|
| 1.0 | total / to-go / baseline | 4e-9 / 6e-9 / 6e-9 |
| 0.9 | total | 5e-9 |
| 0.9 | to-go x gamma^t, baseline x gamma^t | 9e-9, 1e-8 |
| 0.9 | to-go, baseline (as in the notebook, no gamma^t) | 5-9% (documented bias, as the notebook says) |
| 0.9 | ACTION-dependent baseline (negative control) | >=100% (breaks learning, as Q4(c) says) |

## 4. Mutation testing (does the suite catch bugs?)
20/20 deliberately broken versions caught, including: softmax without max-subtraction, wrong score sign,
in-place bandit_step, forward-recursion returns, ignored gamma, G_T instead of G_0, G+V instead of G-V,
missing minus sign in the loss, dividing by T instead of n, probability instead of log-probability,
non-detached or post-step critic values, argmax instead of sampling, uniform or greedy arm choice.

## 5. Answer cross-checks
- Every decimal cited in Q2, Q3, Q4 appears in the notebook outputs (25.6 is 25.58 rounded).
- Q1 variances 0.1225/0.0756/0.06/0.0756/0.1225 reproduced.
- Q2(b): 100,000 simulated runs at alpha=10 give P(prefer A)=0.4002 (theory 0.40; table 0.434 is 1.6 sigma
  with 500 runs). Only 0.5% of runs on A after pull 20 ever recover.
- Q5(a) token-weight table reproduced by brute force. Q5(b): exact enumeration over all 4^4 groups gives
  leave-one-out = 1.00 x exact gradient and group-mean = 0.75 x exact gradient, as claimed.
- Q5(c): 0.9^4 + 0.1^4 = 0.6562.

## 6. Red flags
1. MACHINE-DEPENDENT CARTPOLE NUMBERS (real, medium). The submitted run (PyTorch 2.7.0+cpu) and my run give
   identical results for everything except CartPole: mean last-50 [total, to-go, baseline] =
   [61.8, 202.3, 456.5] vs [61.8, 198.7, 484.0]; worst baseline seed 370.4 vs 459.5. Re-running with
   PyTorch 2.7.0 and NumPy 2.2.6 on my machine reproduced MY numbers, so the cause is hardware/build
   (floating-point differences amplified by sampling and training), not the version number. The ordering and
   conclusions are identical. The answers to Q3(a) and Q4(a) and the report cite the submitted run.
2. Q4(a) factor. The rms shrink is 3.1x to 3.4x on your outputs and 3.7x on mine; v5 says "roughly 3 to 4".
3. No other issues found: no leftover placeholders, no order dependence, no seed-fragile tests, no
   in-place mutation bugs, no dtype/shape problems.
