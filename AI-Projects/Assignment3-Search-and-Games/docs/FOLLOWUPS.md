# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/followups.py`](../src/followups.py). Numbers: [`../results/followups.json`](../results/followups.json).

## Does the A* result hold beyond four routes?
| 380 city pairs | Optimal | Mean cost / optimal | Worst | Mean expanded |
| --- | --- | --- | --- | --- |
| UCS | 380 | 1.000 | 1.00 | 10.2 |
| A* | 380 | 1.000 | 1.00 | 5.8 |
| WA* 1.4 | 362 | 1.003 | 1.12 | 4.8 |
| WA* 2 | 326 | 1.009 | 1.18 | 4.3 |
| WA* 5 | 296 | 1.018 | 1.49 | 4.1 |
| greedy | 275 | 1.047 | 1.97 | 4.1 |

## Where does the saving in the cut-off search come from?
| Alpha-beta from the empty board | Successor computations |
| --- | --- |
| neither | 23,177 |
| cutoff only | 11,894 |
| cache only | 5,031 |
| both | 3,838 |

## A weakness in the supplied cache
The provided cut-off search caches results by board only and ignores the alpha-beta window. Searching to full depth from each of the 4,520 non-terminal positions, it returns a wrong value on 7 and a sub-optimal move on 2. This is in the supplied scaffolding, not in the graded lines, and it did not make the depth 5 to 8 players lose a game from the start.

## MCTS with many more games
| MCTS, 1000 simulations: games lost | vs perfect, one fixed line | vs perfect, varied | vs random |
| --- | --- | --- | --- |
| provided | 179 of 300 | 161 of 300 | 31 of 300 |
| most visited | 26 of 300 | 77 of 300 | 4 of 300 |
| draw credit | 89 of 300 | 108 of 300 | 13 of 300 |
| both changes | 1 of 300 | 12 of 300 | 0 of 300 |

| Simulations per move | As provided: lost to varied perfect | Both changes: lost to varied perfect |
| --- | --- | --- |
| 100 | 221 of 300 (74%) | 89 of 300 (30%) |
| 300 | 201 of 300 (67%) | 42 of 300 (14%) |
| 1,000 | 161 of 300 (54%) | 12 of 300 (4%) |
| 3,000 | 111 of 300 (37%) | 0 of 300 (0%) |

The changed MCTS rules are a large improvement. At 1,000 simulations they still lost 12 of 300 (4%) games to a perfect player that varies its moves (the code as provided lost 161 of 300 (54%)). At 3,000 simulations they lost 0 of 300 (0%), the provided rules 111 of 300 (37%).

A perfect player that always answers the same way tests only one line of play, so the table shows both kinds.
