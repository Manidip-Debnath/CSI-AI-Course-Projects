# Policy Gradients: REINFORCE from a Bandit to CartPole: one-page summary

Manidip Debnath, Oakland University. AI course, Assignment 6. Student coursework.

| Measure (submitted work) | Value |
| --- | --- |
| Variance of the one-pull estimate at the start, b = 0 / 0.5 | 0.1225 / 0.0600 |
| Mean final pi(B): alpha 0.5 b 0 / alpha 0.5 b 0.5 / alpha 10 | 0.896 / 0.956 / 0.566 |
| Alpha 10 runs ending on the worse arm | 43.4% |
| CartPole, last 50 episodes, 5 seeds: total / to-go / baseline | 61.8 / 202.3 / 456.5 |
| Bias from dropping gamma^t (exact check, gamma 0.9) | 5 to 9% |
| Scale of the group-mean gradient, K = 4 | 3/4 |

**Main follow-up findings.** The ranking holds with 50 seeds per method. The levels move a lot with five seeds: 95% of random choices of five give a mean between 44 and 124 (total return), 146 and 417 (reward-to-go) and 407 and 498 (learned baseline). The same ordering of means appears in 99.5% of such choices, and the same ordering of worst seeds in 91.4%. The best constant baseline for two arms weights each arm's pay rate by the OTHER arm's probability. It equals the expected reward only at 50/50. The report's derivation for the starting point is correct; its conclusion states it generally. In practice it made no visible difference here: b = J, the best b and b = 0.5 learn equally fast, and all three are far better than b = 0.

| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| Ranking: learned baseline > reward-to-go > total return | 50 seeds: 476 / 278 / 77 | Holds |
| With the total return no seed exceeds 107 steps | 18.0% of 50 seeds exceed 107; the best reaches 268 | True for those 5 seeds only |
| With the learned baseline every seed ends at 370 or more | 94.0% of 50 reach 400; the worst ends at 119 | Usually, not always |
| The baseline shrinks the weights mainly by removing their mean | Medians: rms 64 to 22, std 24 to 22. A batch average with no critic scores 463 | Holds |
| The bias from dropping gamma^t is small compared with the variance it avoids | On CartPole: with gamma^t 311 (se 24, 30 seeds), without 278 (se 23) | No clear difference seen |
| The best constant baseline is the policy's own expected reward | Only while both arms are equally likely. At pi(B) = 0.9 it is 0.42, while J = 0.58 | Holds at the start only |
| Only 0.5% of runs on the worse arm after 20 pulls ever recover | 0.5% by pull 200, 3.8% by pull 2000 | 'Ever' is too strong |
| With alpha 10, 43.4% of runs end on the worse arm | 100,000 runs: 40.1% | Holds; 40% is the better estimate |
| The group mean scales the gradient by (K-1)/K | All 256 groups enumerated: 0.75 at pi(B) 0.5 and 0.75 at 0.9 | Holds |
| 104,503 test cases, exact-gradient check and 20 injected bugs | Both scripts re-run: same counts, 1 flagged case, all 20 bugs caught | Reproduced |

## Limitations
- Two small problems. Nothing here shows how the methods behave on larger tasks, and no language model was trained.
- One step size, network size and episode count for CartPole, as submitted.
- CartPole numbers depend on the machine and build; expect different values, not necessarily a different ranking.
- The five-seed percentages are resampled from the 50 seeds that were run.
- The browser playground is a JavaScript copy of the physics and update rules, with one trained network per method.
