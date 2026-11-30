<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# Four Core Skills of AI: Search, Learning, Uncertainty and Reward

Manidip Debnath, Oakland University. AI course, Assignment 7. Student coursework.

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A delivery robot needs four skills: finding routes and moves, learning from data, deciding under uncertainty and learning from reward. The submission is kept unchanged; the extension runs its code, repeats its single runs many times and adds a playground.

![Assignment 7 at a glance](assets/glance.svg)

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A7_extensions.ipynb) | [Slides](docs/A7_slides.pdf) | [Report](docs/A7_extension_report.pdf) | [Submitted notebook](submission/notebook/four_core_skills_completed.ipynb) | [Submitted report](submission/report/Manidip_Debnath_IEEE_Report.pdf)

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, report with LaTeX source and printed outputs in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, follow-up experiments, animations, playground, report, slides and tests |

AI assistance (Claude) was used on this project, including the extension.

## Results
| Measure (submitted work) | Value |
| --- | --- |
| Submitted tests passing | 13 of 13 |
| Places expanded in the town: A* / uniform-cost search | 5 / 8 |
| Positions alpha-beta visits from 20 matches | 5,407 of 28,656 |
| Test error of polynomials of degree 1 / 3 / 9 | 2.94 / 4.81 / 48.95 |
| kNN test accuracy for k = 1 / 5 / 15 / 40 | 0.775 / 0.925 / 0.950 / 0.425 |
| Value of the rain sensor / of a perfect forecast | 0.36 / 0.80 |
| Q-learning, epsilon 0.3: mean return, last 100 episodes | 0.723 |
| Policy gradient: P(route B) after 100 updates | 0.972 |

## Checking the claims
| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| All 13 tests pass and the notebook prints its SUMMARY line | Re-run: 13 pass, SUMMARY line identical | Reproduced |
| On the depot floor the Manhattan heuristic expands 40 cells, about a quarter fewer than h = 0 | 5,000 random orders for ties: 25 to 40 cells, median 36; h = 0 needs 51 to 53 | True for this tie order |
| Alpha-beta visits about 19% of minimax's positions from 20 matches | Trying 'take 2' first: 803 positions, 2.8% | Holds for this move order |
| From 7 matches, tree search picks the winning move | 7 matches: 100% of seeds. At 300 iterations, 13 matches: 77%; 16 matches: 52% | Holds at 7; larger games need more iterations |
| Without the exploration bonus a good move can be dropped for good | Bonus removed, 7 matches: right in 80% of seeds, against 100% | Holds |
| The straight line has the smallest test error | 83% of 5,000 new data sets; median test error 4.7 / 6.6 / 89,049 | Holds |
| k = 15 is best on the test deliveries | 3,000 new data sets: mean accuracy 0.879 against 0.872 for k = 5; it beats k = 5 in 42% and loses in 31% | Holds on average, narrowly |
| The sensor is worth most where a reading is most likely to change the decision (0.1) | Peak at 0.1 confirmed. Chance of changing the decision: 17% just below, 83% just above | Peak holds; the reason is imprecise |
| Q-learning with epsilon 0.3 finds the best actions | 2,000 seeds: 83%. Epsilon 0.5: 100% | Usually, not always |
| Epsilon 0.1 is not enough exploration in 500 episodes | 0.7% of seeds succeed; with 5,000 episodes 42% | Holds |
| The policy gradient learns to prefer route B | 100,000 runs: median P(B) 0.980, none below 0.5 after 100 updates | Holds |

## 1. Search
![A* and uniform-cost search expanding the depot floor](figures/anim/astar_floor.gif)

Cost and optimality do not depend on how ties are broken, but the number of expanded cells does. The notebook's 40 is the largest count seen over 5,000 random tie orders. How much alpha-beta saves depends on which move it tries first.

| Depot floor, ties broken at random | Fewest cells | Median | Most |
| --- | --- | --- | --- |
| Manhattan distance | 25 | 36 | 40 |
| h = 0 | 51 | 52 | 53 |

| Matches | Minimax | Alpha-beta, take 1 first | Alpha-beta, take 2 first |
| --- | --- | --- | --- |
| 10 | 232 | 122 | 68 |
| 20 | 28,656 | 5,407 | 803 |
| 30 | 3,524,577 | 199,503 | 21,353 |

![How often tree search chooses the winning move](figures/anim/mcts_sizes.gif)

With 300 iterations the search is reliable up to about 11 matches and falls to a coin flip by 14. More iterations bring it back.

| Matches | Iterations | Seeds | Winning move chosen |
| --- | --- | --- | --- |
| 7 | 300 | 500 | 100% |
| 10 | 300 | 500 | 100% |
| 13 | 300 | 500 | 77% |
| 16 | 300 | 500 | 52% |
| 13 | 1,000 | 200 | 100% |
| 16 | 1,000 | 200 | 68% |
| 16 | 3,000 | 200 | 100% |

## 2. Learning from data
![Polynomial fits to different draws of ten deliveries](figures/anim/overfitting.gif)

In the notebook's draw all 20 test deliveries lie inside the training range, so the degree-9 error comes from swings between the training points. Other draws are often far worse because the curve is also used beyond the ends. The learning rate 0.05 is below the largest stable value of 0.080 for these data.

| Polynomial degree | Median test error | 90th percentile |
| --- | --- | --- |
| 1 | 4.7 | 7.4 |
| 3 | 6.6 | 20.1 |
| 9 | 89,049.2 | 547,343,703.7 |

| Deliveries to learn from | Mean slope w | Typical distance from 4 |
| --- | --- | --- |
| 10 | 3.982 | 0.352 |
| 30 | 3.997 | 0.194 |
| 100 | 4.001 | 0.105 |
| 1,000 | 3.999 | 0.033 |

![Decision regions of k-nearest neighbors as k grows](figures/anim/knn.gif)

The notebook says itself that k should be chosen on a validation set. Here k was compared on the test deliveries, so 0.950 is an optimistic figure for the chosen k. Before the split each class has exactly 40 deliveries, so the majority class of the training half is the minority of the test half: k = 40 cannot reach 0.5 when the training half is unbalanced.

## 3. Uncertainty
![Value of the sensor as the prior changes](figures/anim/voi.gif)

The sensor is worth something only for priors between 0.014 and 0.333. Outside that range neither reading changes the action.

## 4. Reward
![Share of seeds with optimal actions against episodes](figures/anim/q_learning.gif)

The notebook's seed 0 succeeded with epsilon 0.3. More exploration succeeds more often but earns less while learning. Starting every Q at 1 and acting greedily, with no random actions at all (added), also ends with the best action in every cell.

| Epsilon (500 episodes) | Seeds with optimal actions | Mean return, last 100 |
| --- | --- | --- |
| 0 | 0.0% | 0.500 |
| 0.1 | 0.7% | 0.496 |
| 0.3 | 83.0% | 0.664 |
| 0.5 | 100.0% | 0.644 |
| 1 | 100.0% | 0.505 |

![Probability of route B over updates](figures/anim/policy.gif)

On this two-route problem, removing the group baseline made no visible difference. A group of 2 learns nothing in more than half of its updates.

| Setting, 100 updates | Median P(B) | 5th percentile | Above 0.95 | Groups with equal rewards |
| --- | --- | --- | --- | --- |
| group of 8, group mean | 0.980 | 0.963 | 99% | 4.4% |
| group of 8, no baseline | 0.984 | 0.964 | 99% | 4.5% |
| group of 2, group mean | 0.971 | 0.881 | 79% | 55.1% |
| group of 32, group mean | 0.981 | 0.974 | 100% | 0.0% |

## Playground
![The playground in use](figures/anim/demo.gif)

*A recording of the browser playground.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser to try it yourself.

## Limitations
- Four tiny made-up problems. Nothing here shows how the methods behave on larger or real tasks.
- Repeated runs use the same made-up rules with new random numbers.
- Tie orders, move orders and the starting-value experiment were added; the notebook does not ask for them.
- The browser playground is a JavaScript copy of the rules, not the Python code.
- The report's 17 references were not checked.

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py       # repeated runs, about 2 minutes on 2 cores
python src/make_figures.py
python src/record_demo.py     # needs playwright
python src/make_docs.py       # slides to PDF needs LibreOffice
python src/make_notebook.py   # needs jupyter
```

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original assignment files |
| `src/` | Loader for the submitted code, experiments and generators |
| `results/` | Numbers from the repeated runs |
| `figures/`, `assets/` | Charts, animations and banner |
| `docs/` | Playground, summary, follow-ups, report, slides and scope |
| `notebooks/` | Executed extension notebook |
| `tests/` | Tests |
