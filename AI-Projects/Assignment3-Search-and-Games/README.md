<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# Heuristic Search and Game-Tree Search

Manidip Debnath, Oakland University. AI course, Assignment 3. Student coursework.

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A* route finding on a 20-city map, then minimax, alpha-beta and Monte Carlo tree search playing tic-tac-toe. The submission is kept unchanged; the extension runs its code, tests its claims and adds a playground.

![Assignment 3 at a glance](assets/glance.svg)

![Uniform-cost search and A* expanding cities from E to T](figures/anim/astar_race.gif)

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A3_extensions.ipynb) | [Slides](docs/A3_slides.pdf) | [Report](docs/A3_extension_report.pdf) | [A* notebook](submission/notebook/A-star_Debnath.ipynb) | [Games notebook](submission/notebook/Games_and_Monte_Carlo_Tree_Search_Debnath.ipynb) | [Submitted report](submission/report/Assignment3_IEEE_Report_Debnath.pdf)

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Two notebooks, report and outputs in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, many more games, animations, playground, report, slides and tests |

AI assistance (Claude) was used to build the extension.

## Results
| Measure (submitted work) | Value |
| --- | --- |
| Optimal route costs r1 to r4 | 418, 910, 805, 445 |
| Cities expanded, A* against uniform-cost | 5/14/13/8 against 12/18/19/11 |
| Value of the empty tic-tac-toe board | 0 (a draw) |
| Successor computations: minimax / alpha-beta | 549,945 / 23,177 |
| Games where the perfect player loses (188 as X, 733 as O) | 0 |
| MCTS as provided against random, 50 games (W/D/L) | 46/1/3 |

## Checking the claims
| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| A* is optimal and expands less than uniform-cost on r1 to r4 | All 380 city pairs: optimal on 380, fewer expansions on 351, more on 0 | Holds beyond the four |
| Alpha-beta gives the minimax value with 4.2% of the work | Re-run of the submitted code | Reproduced |
| Depth-limited alpha-beta needs 0.7% of the work | Cut-off alone 11,894, cache alone 5,031, both 3,838 | Reproduced; two effects combined |
| From depth 5 the player never lost (100 games) | Every opponent reply: never loses at depths 5 to 8 | Holds, now exhaustive |
| Provided MCTS loses 14 of 20 games to a perfect player | Lost 161 of 300 (54%) | Holds, at a lower rate |
| Draw credit plus most visited gives the best result (16 draws of 16) | Varied perfect player: lost 12 of 300 (4%) at 1,000 simulations, 0 of 300 (0%) at 3,000 | Best of four; needs more than 1,000 |
| The drop from 300 to 1000 simulations is noise | Losses to random: 31 at 300, 31 at 1000 | Holds |

## Route finding
![Raising the weight on the heuristic](figures/anim/weight_sweep.gif)

![Six strategies over all city pairs](figures/anim/all_pairs.gif)

| 380 city pairs | Optimal | Mean cost / optimal | Worst | Mean expanded |
| --- | --- | --- | --- | --- |
| UCS | 380 | 1.000 | 1.00 | 10.2 |
| A* | 380 | 1.000 | 1.00 | 5.8 |
| WA* 1.4 | 362 | 1.003 | 1.12 | 4.8 |
| WA* 2 | 326 | 1.009 | 1.18 | 4.3 |
| WA* 5 | 296 | 1.018 | 1.49 | 4.1 |
| greedy | 275 | 1.047 | 1.97 | 4.1 |

## Game search
![Which depth cut-offs can lose](figures/anim/depth.gif)

| Alpha-beta from the empty board | Successor computations |
| --- | --- |
| neither | 23,177 |
| cutoff only | 11,894 |
| cache only | 5,031 |
| both | 3,838 |

The provided cut-off search caches results by board only and ignores the alpha-beta window. Searching to full depth from each of the 4,520 non-terminal positions, it returns a wrong value on 7 and a sub-optimal move on 2. This is in the supplied scaffolding, not in the graded lines, and it did not make the depth 5 to 8 players lose a game from the start.

## Monte Carlo tree search
![Simulations spreading over the moves](figures/anim/mcts_visits.gif)

![Four versions of the final rules](figures/anim/mcts_variants.gif)

| MCTS, 1000 simulations: games lost | vs perfect, one fixed line | vs perfect, varied | vs random |
| --- | --- | --- | --- |
| provided | 179 of 300 | 161 of 300 | 31 of 300 |
| most visited | 26 of 300 | 77 of 300 | 4 of 300 |
| draw credit | 89 of 300 | 108 of 300 | 13 of 300 |
| both changes | 1 of 300 | 12 of 300 | 0 of 300 |

![Losses to a random player by simulation budget](figures/anim/mcts_budget.gif)

| Simulations per move | As provided: lost to varied perfect | Both changes: lost to varied perfect |
| --- | --- | --- |
| 100 | 221 of 300 (74%) | 89 of 300 (30%) |
| 300 | 201 of 300 (67%) | 42 of 300 (14%) |
| 1,000 | 161 of 300 (54%) | 12 of 300 (4%) |
| 3,000 | 111 of 300 (37%) | 0 of 300 (0%) |

## Playground
![The playground in use: route search, then a game of tic-tac-toe](figures/anim/demo.gif)

*A recording of the browser playground, a JavaScript copy of the algorithms.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser: run the searches on the map, and play tic-tac-toe against the provided MCTS, the changed one or a perfect player.

## Limitations
- The follow-up checks run the submitted functions, but each MCTS row is one seed set of 300 games, so differences of a few games mean little.
- The perfect opponents are built from exact values; a different tie rule changes the MCTS loss counts.
- Everything about routes is one 20-city map, and everything about games is 3 by 3 tic-tac-toe.
- The browser demo is a JavaScript copy of the algorithms, not the submitted Python.

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py      # about 40 minutes on two cores
python src/make_figures.py
python src/make_demo.py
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
