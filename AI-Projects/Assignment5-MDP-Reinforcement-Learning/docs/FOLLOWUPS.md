# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/followups.py`](../src/followups.py). Numbers: [`../results/followups.json`](../results/followups.json).

## Shared seed
In the TD(0) cells the environment and the agent are created with the same seed, so they draw the same stream of random numbers. One number then picks the action and also decides whether the move slips. Because 'left' is chosen when that number is high, and slips happen when it is high, only 'left' ever slips (40% of the time); the other three moves never do. TD(0) then learns the value of this other world (-0.628) and not the specified one (-0.595). The seeding is in cells marked 'Do not modify' and in the TODO 8 test. The submitted TD functions themselves are correct.

| Random policy, same step size 0.01 | Same seed | Separate seeds |
| --- | --- | --- |
| Slip rate when intending up / right / down / left | 0% / 0% / 0% / 40% | 10% / 10% / 10% / 10% |
| TD estimate of V(S), episodes 1500 to 3000, 100 runs | -0.629 | -0.596 |
| Exact value of the world being simulated | -0.628 | -0.595 |

## Step sizes (separate seeds, 100 runs each)
| TD(0) step size | RMS error, 30 episodes | 300 | 3000 | Estimate of V(S), episodes 1500 to 3000 |
| --- | --- | --- | --- | --- |
| 0.01 | 0.357 | 0.204 | 0.032 | -0.596 |
| 0.05 | 0.270 | 0.077 | 0.062 | -0.602 |
| 0.2 | 0.178 | 0.132 | 0.137 | -0.623 |
| 1/N(s) | 0.231 | 0.102 | 0.053 | -0.547 |
| 10/(10+N(s)) | 0.287 | 0.102 | 0.032 | -0.596 |

With separate seeds the ranking of the three constant step sizes stays the same. 1/N(s) is still biased after 3000 episodes because its early, wrong targets fade slowly; 10/(10+N(s)) does as well as 0.01.

## Where the best policy changes
At slip 0.1 and discount 0.9, moving up beats moving right at S from slip 0.0480. Cells (1,2) and (1,3) switch to up at discounts 0.9059 and 0.9530.

## Exploration
| Epsilon | Runs | Policy scores 0.5416+ | Worst policy value | Training return |
| --- | --- | --- | --- | --- |
| 0.0 | 40 | 0.0% | 0.000 | 0.000 |
| 0.05 | 200 | 97.5% | 0.462 | 0.498 |
| 0.1 | 200 | 98.5% | 0.467 | 0.453 |
| 0.3 | 200 | 86.0% | 0.467 | 0.240 |
| 1.0 | 200 | 40.5% | 0.367 | -0.594 |

With epsilon 0 a reward needs a chain of sideways slips: 6.6e-06 per episode. Too much exploring also hurts what is learned in 5000 episodes.

## Q-learning and SARSA
Mean training return over the last 500 of 3000 episodes: Q-learning 0.4527, SARSA 0.4487. Greedy policy value at S: 0.5414 and 0.5316. The gap is real over 200 seeds but small, and applies to this world, step size and epsilon only.

## Notes on the files
The paper's appendix shows NumPy 2.5.3 while the submitted notebook and program output show 2.2.6. The paper refers to a supplementary/ folder, but the files are in outputs/. The separate re-implementation it mentions is not among the files, so it was not re-run.
