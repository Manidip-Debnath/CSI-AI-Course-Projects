# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/`](../src/). Numbers: [`../results/`](../results/).

## CartPole over 50 seeds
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

## The weights
| Weights, median over runs (last 10 updates) | Mean | Standard deviation | Root mean square |
| --- | --- | --- | --- |
| reward-to-go | 59.0 | 24.4 | 64.0 |
| batch-mean baseline (added) | -0.0 | 24.5 | 24.5 |
| learned baseline | 0.1 | 21.7 | 21.8 |

## The best constant baseline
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
| Step size | b = 0: worse arm | b = 0.5: worse arm |
| --- | --- | --- |
| 0.1 | 2.4% | 0.2% |
| 0.5 | 7.1% | 0.9% |
| 1 | 14.8% | 3.4% |
| 2 | 25.6% | 9.7% |
| 5 | 37.6% | 22.7% |
| 10 | 40.1% | 22.4% |

A baseline makes large steps much less likely to lock onto the worse arm, but does not remove the problem.

## Notes on the files
The notes that came with the submitted package are kept in submission/original_README.md. They say the report's 12 references were typed from memory; they were not checked here.
