# Four Core Skills of AI: Search, Learning, Uncertainty and Reward: one-page summary

Manidip Debnath, Oakland University. AI course, Assignment 7. Student coursework.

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

## Limitations
- Four tiny made-up problems. Nothing here shows how the methods behave on larger or real tasks.
- Repeated runs use the same made-up rules with new random numbers.
- Tie orders, move orders and the starting-value experiment were added; the notebook does not ask for them.
- The browser playground is a JavaScript copy of the rules, not the Python code.
- The report's 17 references were not checked.
