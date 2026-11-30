# Planning and Learning on a Slippery Ledge: one-page summary

Manidip Debnath, Oakland University. AI course, Assignment 5. Student coursework.

| Measure (submitted work) | Value |
| --- | --- |
| Value at S: random policy / safe route / best | -0.5950 / 0.5416 / 0.5452 |
| Value iteration sweeps (slip 0.1 / slip 0) | 22 / 6 |
| Best first move turns from right to up at slip | 0.05 |
| Monte Carlo estimate of the random policy, 5000 episodes | -0.5927 (exact -0.5950) |
| TD(0) RMS error after 3000 episodes, step 0.01 / 0.05 / 0.2 | 0.043 / 0.076 / 0.119 |
| Value of the Q-learning policy at S | 0.5416 |
| Training return, Q-learning / SARSA (6 seeds) | 0.4535 / 0.4411 |

**Main follow-up finding.** In the TD(0) cells the environment and the agent are created with the same seed, so they draw the same stream of random numbers. One number then picks the action and also decides whether the move slips. Because 'left' is chosen when that number is high, and slips happen when it is high, only 'left' ever slips (40% of the time); the other three moves never do. TD(0) then learns the value of this other world (-0.628) and not the specified one (-0.595). The seeding is in cells marked 'Do not modify' and in the TODO 8 test. The submitted TD functions themselves are correct.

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

## Limitations
- One small made-up world (15 cells). Nothing here shows how these methods behave on larger problems.
- Follow-ups use step size 0.1 for Q-learning and SARSA, as submitted; other values were not tried.
- The Q-learning and SARSA cells also use equal seeds. Their random draws drift apart after the first exploring steps, and the follow-ups with separate seeds give similar results.
- The browser playground is a JavaScript copy of the rules, not the submitted Python.
