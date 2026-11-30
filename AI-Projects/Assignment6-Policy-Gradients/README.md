<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# Policy Gradients: REINFORCE from a Bandit to CartPole

Manidip Debnath, Oakland University. AI course, Assignment 6. Student coursework.

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A policy learned directly by gradient ascent: first on a two-armed bandit where the exact answer is known, then on CartPole with three ways of weighting the actions. The submission is kept unchanged; the extension runs its code, tests its claims further and adds a playground.

![Assignment 6 at a glance](assets/glance.svg)

![Three trained policies balancing the pole](figures/anim/balance.gif)

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A6_extensions.ipynb) | [Slides](docs/A6_slides.pdf) | [Report](docs/A6_extension_report.pdf) | [Submitted notebook](submission/notebook/policy_gradients_completed.ipynb) | [Submitted report](submission/report/IEEE_report_From_Bandits_to_Balancing_Poles.pdf)

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, report, outputs and verification scripts in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, follow-up experiments, animations, playground, report, slides and tests |

AI assistance (Claude) was used on this project, including the extension.

## Results
| Measure (submitted work) | Value |
| --- | --- |
| Variance of the one-pull estimate at the start, b = 0 / 0.5 | 0.1225 / 0.0600 |
| Mean final pi(B): alpha 0.5 b 0 / alpha 0.5 b 0.5 / alpha 10 | 0.896 / 0.956 / 0.566 |
| Alpha 10 runs ending on the worse arm | 43.4% |
| CartPole, last 50 episodes, 5 seeds: total / to-go / baseline | 61.8 / 202.3 / 456.5 |
| Bias from dropping gamma^t (exact check, gamma 0.9) | 5 to 9% |
| Scale of the group-mean gradient, K = 4 | 3/4 |

## Checking the claims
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

## CartPole over 50 seeds
![Training curves, median and middle half](figures/anim/cartpole_curves.gif)

![Final result of every seed](figures/anim/cartpole_seeds.gif)

| CartPole, mean length over the last 50 episodes | Seeds | Mean | Standard error | Median | Worst | Best | 400 or more |
| --- | --- | --- | --- | --- | --- | --- | --- |
| total return | 50 | 77 | 7 | 62 | 18 | 268 | 0.0% |
| reward-to-go | 50 | 278 | 23 | 211 | 39 | 500 | 36.0% |
| learned baseline | 50 | 476 | 8 | 491 | 119 | 500 | 94.0% |
| batch-mean baseline (added) | 50 | 463 | 11 | 491 | 123 | 500 | 90.0% |
| reward-to-go x gamma^t (added) | 30 | 311 | 24 | 290 | 108 | 500 | 23.3% |

The ranking holds with 50 seeds per method. The levels move a lot with five seeds: 95% of random choices of five give a mean between 44 and 124 (total return), 146 and 417 (reward-to-go) and 407 and 498 (learned baseline). The same ordering of means appears in 99.5% of such choices, and the same ordering of worst seeds in 91.4%.

Seeds 0 to 4 on this third environment (PyTorch 2.15.0) give 61.8 / 198.7 / 484.0. The submitted run gave 61.8 / 202.3 / 456.5 and the report's re-run 61.8 / 198.7 / 484.0.

'Batch-mean' subtracts the mean reward-to-go of the 5 episodes in an update and uses no second network. 'Discounted' multiplies the reward-to-go by gamma^t. Both use the submitted functions inside the same loop.

## What the baseline removes
![Mean, standard deviation and root mean square of the weights](figures/anim/weights.gif)

| Weights, median over runs (last 10 updates) | Mean | Standard deviation | Root mean square |
| --- | --- | --- | --- |
| reward-to-go | 59.0 | 24.4 | 64.0 |
| batch-mean baseline (added) | -0.0 | 24.5 | 24.5 |
| learned baseline | 0.1 | 21.7 | 21.8 |

## Which baseline gives the least noise?
![Variance against baseline as the policy changes](figures/anim/best_baseline.gif)

| pi(B) | Expected reward J | Best b | Variance, b = 0 | Variance, b = J | Variance, best b |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 0.500 | 0.500 | 0.1225 | 0.0600 | 0.0600 |
| 0.7 | 0.540 | 0.460 | 0.0948 | 0.0517 | 0.0504 |
| 0.9 | 0.580 | 0.420 | 0.0375 | 0.0239 | 0.0216 |
| 0.99 | 0.598 | 0.402 | 0.0040 | 0.0028 | 0.0024 |

The best constant baseline for two arms weights each arm's pay rate by the OTHER arm's probability. It equals the expected reward only at 50/50. The report's derivation for the starting point is correct; its conclusion states it generally. In practice it made no visible difference here: b = J, the best b and b = 0.5 learn equally fast, and all three are far better than b = 0.

| alpha 0.5, 100,000 runs | Mean pi(B), 100 pulls | 200 | 1000 | Worse arm preferred, 200 pulls |
| --- | --- | --- | --- | --- |
| b = 0 | 0.837 | 0.905 | 0.979 | 7.1% |
| b = 0.5 | 0.900 | 0.958 | 0.994 | 0.9% |
| b = J | 0.899 | 0.957 | 0.994 | 1.0% |
| b = best | 0.899 | 0.958 | 0.994 | 0.9% |

## Step size
![Three bandit learners](figures/anim/bandit_learners.gif)

![Share of runs preferring the worse arm against step size](figures/anim/alpha_sweep.gif)

| Step size | b = 0: worse arm | b = 0.5: worse arm |
| --- | --- | --- |
| 0.1 | 2.4% | 0.2% |
| 0.5 | 7.1% | 0.9% |
| 1 | 14.8% | 3.4% |
| 2 | 25.6% | 9.7% |
| 5 | 37.6% | 22.7% |
| 10 | 40.1% | 22.4% |

A baseline makes large steps much less likely to lock onto the worse arm, but does not remove the problem.

## Playground
![The playground in use](figures/anim/demo.gif)

*A recording of the browser playground.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser to try it yourself.

## Limitations
- Two small problems. Nothing here shows how the methods behave on larger tasks, and no language model was trained.
- One step size, network size and episode count for CartPole, as submitted.
- CartPole numbers depend on the machine and build; expect different values, not necessarily a different ranking.
- The five-seed percentages are resampled from the 50 seeds that were run.
- The browser playground is a JavaScript copy of the physics and update rules, with one trained network per method.

## Notes on the files
The notes that came with the submitted package are kept in submission/original_README.md. They say the report's 12 references were typed from memory; they were not checked here.

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py       # bandit, about a minute
python src/cartpole_runs.py   # 230 training runs, about 25 minutes on 2 cores
python src/make_figures.py
python src/build_demo.py
python src/record_demo.py     # needs playwright
python src/make_docs.py       # slides to PDF needs LibreOffice
python src/make_notebook.py   # needs jupyter
```

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original assignment files |
| `src/` | Loader for the submitted code, experiments and generators |
| `results/` | Numbers from the follow-up runs and the three saved policies |
| `figures/`, `assets/` | Charts, animations and banner |
| `docs/` | Playground, summary, follow-ups, report, slides and scope |
| `notebooks/` | Executed extension notebook |
| `tests/` | Tests |
