# Heuristic Search and Game-Tree Search: one-page summary

Manidip Debnath, Oakland University. AI course, Assignment 3. Student coursework.

| Measure (submitted work) | Value |
| --- | --- |
| Optimal route costs r1 to r4 | 418, 910, 805, 445 |
| Cities expanded, A* against uniform-cost | 5/14/13/8 against 12/18/19/11 |
| Value of the empty tic-tac-toe board | 0 (a draw) |
| Successor computations: minimax / alpha-beta | 549,945 / 23,177 |
| Games where the perfect player loses (188 as X, 733 as O) | 0 |
| MCTS as provided against random, 50 games (W/D/L) | 46/1/3 |

**Main follow-up finding.** The changed MCTS rules are a large improvement. At 1,000 simulations they still lost 12 of 300 (4%) games to a perfect player that varies its moves (the code as provided lost 161 of 300 (54%)). At 3,000 simulations they lost 0 of 300 (0%), the provided rules 111 of 300 (37%).

| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| A* is optimal and expands less than uniform-cost on r1 to r4 | All 380 city pairs: optimal on 380, fewer expansions on 351, more on 0 | Holds beyond the four |
| Alpha-beta gives the minimax value with 4.2% of the work | Re-run of the submitted code | Reproduced |
| Depth-limited alpha-beta needs 0.7% of the work | Cut-off alone 11,894, cache alone 5,031, both 3,838 | Reproduced; two effects combined |
| From depth 5 the player never lost (100 games) | Every opponent reply: never loses at depths 5 to 8 | Holds, now exhaustive |
| Provided MCTS loses 14 of 20 games to a perfect player | Lost 161 of 300 (54%) | Holds, at a lower rate |
| Draw credit plus most visited gives the best result (16 draws of 16) | Varied perfect player: lost 12 of 300 (4%) at 1,000 simulations, 0 of 300 (0%) at 3,000 | Best of four; needs more than 1,000 |
| The drop from 300 to 1000 simulations is noise | Losses to random: 31 at 300, 31 at 1000 | Holds |

## Limitations
- The follow-up checks run the submitted functions, but each MCTS row is one seed set of 300 games, so differences of a few games mean little.
- The perfect opponents are built from exact values; a different tie rule changes the MCTS loss counts.
- Everything about routes is one 20-city map, and everything about games is 3 by 3 tic-tac-toe.
- The browser demo is a JavaScript copy of the algorithms, not the submitted Python.
