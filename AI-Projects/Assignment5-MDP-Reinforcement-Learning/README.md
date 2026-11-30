<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# Planning and Learning on a Slippery Ledge

Manidip Debnath, Oakland University. AI course, Assignment 5. Student coursework.

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A robot on a slippery ledge, solved twice: with the model known (policy evaluation, value iteration) and from experience (Monte Carlo, TD(0), Q-learning). The submission is kept unchanged; the extension runs its code, tests its claims further and adds a playground.

![Assignment 5 at a glance](assets/glance.svg)

![The robot following the best policy in real episodes](figures/anim/robot_walk.gif)

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A5_extensions.ipynb) | [Slides](docs/A5_slides.pdf) | [Report](docs/A5_extension_report.pdf) | [Submitted notebook](submission/notebook/Manidip_Debnath_mdps_and_rl.ipynb) | [Submitted paper](submission/report/Manidip_Debnath_Assignment5_Paper.pdf)

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, paper and outputs in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, follow-up experiments, animations, playground, report, slides and tests |

AI assistance (Claude) was used to build the extension.

## Results
| Measure (submitted work) | Value |
| --- | --- |
| Value at S: random policy / safe route / best | -0.5950 / 0.5416 / 0.5452 |
| Value iteration sweeps (slip 0.1 / slip 0) | 22 / 6 |
| Best first move turns from right to up at slip | 0.05 |
| Monte Carlo estimate of the random policy, 5000 episodes | -0.5927 (exact -0.5950) |
| TD(0) RMS error after 3000 episodes, step 0.01 / 0.05 / 0.2 | 0.043 / 0.076 / 0.119 |
| Value of the Q-learning policy at S | 0.5416 |
| Training return, Q-learning / SARSA (6 seeds) | 0.4535 / 0.4411 |

## Checking the claims
| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| TD(0) error after 3000 episodes: 0.043 / 0.076 / 0.119 | These runs share one seed between environment and agent, which changes the world. Separate seeds, 100 runs: 0.032 / 0.062 / 0.137 | Numbers affected; ranking holds |
| A decaying step size such as 1/N(s) is the usual remedy | After 3000 episodes: 1/N(s) 0.053, 10/(10+N(s)) 0.032, constant 0.01 0.032 | Depends on the schedule |
| The best move at S becomes up at slip 0.05 | Exact switch at 0.0480 | Holds on the 0.01 grid used |
| With epsilon 0 the robot learns nothing | No run of 40 found a useful policy; the chance of any reward in a 5000-episode run is 3.3% | Holds almost always |
| The learned greedy policy is as good as value iteration's | Scores 0.5416 or more in 98.5% of 200 runs (epsilon 0.1) and 86.0% (epsilon 0.3) | Usually |
| The two mistakes are in the rarely visited cells (1,2) and (1,3) | Differ from value iteration in 100.0% and 86.5% of 200 runs | Holds |
| No reliable difference between Q-learning and SARSA with 6 seeds | 200 seeds: Q-learning ahead by 0.0040 (95% interval 0.0014 to 0.0065) | Small difference appears |
| Monte Carlo agrees with the exact value | 40 runs: -0.5958 with separate seeds, -0.5942 with a shared seed | Holds |

## Main finding: a shared seed changes the world
![Slip rate of each move with shared and separate seeds](figures/anim/seed_coupling.gif)

![TD estimate with shared and separate seeds](figures/anim/td_bias.gif)

In the TD(0) cells the environment and the agent are created with the same seed, so they draw the same stream of random numbers. One number then picks the action and also decides whether the move slips. Because 'left' is chosen when that number is high, and slips happen when it is high, only 'left' ever slips (40% of the time); the other three moves never do. TD(0) then learns the value of this other world (-0.628) and not the specified one (-0.595). The seeding is in cells marked 'Do not modify' and in the TODO 8 test. The submitted TD functions themselves are correct.

| Random policy, same step size 0.01 | Same seed | Separate seeds |
| --- | --- | --- |
| Slip rate when intending up / right / down / left | 0% / 0% / 0% / 40% | 10% / 10% / 10% / 10% |
| TD estimate of V(S), episodes 1500 to 3000, 100 runs | -0.629 | -0.596 |
| Exact value of the world being simulated | -0.628 | -0.595 |

## Planning
![Value iteration sweep by sweep](figures/anim/value_iteration.gif)

![Best policy as the slip probability grows](figures/anim/slip_sweep.gif)

At slip 0.1 and discount 0.9, moving up beats moving right at S from slip 0.0480. Cells (1,2) and (1,3) switch to up at discounts 0.9059 and 0.9530.

## Step sizes
![TD error for five step size rules](figures/anim/step_sizes.gif)

| TD(0) step size | RMS error, 30 episodes | 300 | 3000 | Estimate of V(S), episodes 1500 to 3000 |
| --- | --- | --- | --- | --- |
| 0.01 | 0.357 | 0.204 | 0.032 | -0.596 |
| 0.05 | 0.270 | 0.077 | 0.062 | -0.602 |
| 0.2 | 0.178 | 0.132 | 0.137 | -0.623 |
| 1/N(s) | 0.231 | 0.102 | 0.053 | -0.547 |
| 10/(10+N(s)) | 0.287 | 0.102 | 0.032 | -0.596 |

With separate seeds the ranking of the three constant step sizes stays the same. 1/N(s) is still biased after 3000 episodes because its early, wrong targets fade slowly; 10/(10+N(s)) does as well as 0.01.

## Exploration
![Greedy policy while Q-learning trains](figures/anim/q_learning.gif)

![Effect of epsilon over many seeds](figures/anim/exploration.gif)

| Epsilon | Runs | Policy scores 0.5416+ | Worst policy value | Training return |
| --- | --- | --- | --- | --- |
| 0.0 | 40 | 0.0% | 0.000 | 0.000 |
| 0.05 | 200 | 97.5% | 0.462 | 0.498 |
| 0.1 | 200 | 98.5% | 0.467 | 0.453 |
| 0.3 | 200 | 86.0% | 0.467 | 0.240 |
| 1.0 | 200 | 40.5% | 0.367 | -0.594 |

With epsilon 0 a reward needs a chain of sideways slips: 6.6e-06 per episode. Too much exploring also hurts what is learned in 5000 episodes.

## Q-learning and SARSA
![Difference in training return over 200 seeds](figures/anim/sarsa_gap.gif)

Mean training return over the last 500 of 3000 episodes: Q-learning 0.4527, SARSA 0.4487. Greedy policy value at S: 0.5414 and 0.5316. The gap is real over 200 seeds but small, and applies to this world, step size and epsilon only.

## Notes on the files
The paper's appendix shows NumPy 2.5.3 while the submitted notebook and program output show 2.2.6. The paper refers to a supplementary/ folder, but the files are in outputs/. The separate re-implementation it mentions is not among the files, so it was not re-run.

## Playground
![The playground in use](figures/anim/demo.gif)

*A recording of the browser playground.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser to try it yourself.

## Limitations
- One small made-up world (15 cells). Nothing here shows how these methods behave on larger problems.
- Follow-ups use step size 0.1 for Q-learning and SARSA, as submitted; other values were not tried.
- The Q-learning and SARSA cells also use equal seeds. Their random draws drift apart after the first exploring steps, and the follow-ups with separate seeds give similar results.
- The browser playground is a JavaScript copy of the rules, not the submitted Python.

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py      # about 10 minutes on 2 cores
python src/make_figures.py
python src/record_demo.py    # needs playwright
python src/make_docs.py      # slides to PDF needs LibreOffice
python src/make_notebook.py  # needs jupyter
```

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original assignment files |
| `src/` | Loader for the submitted code, checks and generators |
| `results/` | Numbers from the follow-up runs |
| `figures/`, `assets/` | Charts, animations and banner |
| `docs/` | Playground, summary, follow-ups, report, slides and scope |
| `notebooks/` | Executed extension notebook |
| `tests/` | Tests |
