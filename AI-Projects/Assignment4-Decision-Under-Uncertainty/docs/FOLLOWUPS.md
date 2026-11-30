# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/followups.py`](../src/followups.py). Numbers: [`../results/followups.json`](../results/followups.json).

## Is the saving typical?
The submitted simulation is one sample. Its saving of 30,380 dollars is below the middle of 1,000 samples (36,330); t* beat 0.5 in 1,000 of them. Choosing the threshold that looked best on one sample did slightly worse on average than using the formula (-4.017 against -3.993 dollars per transaction).

## Miscalibrated scores
| Expected loss per transaction, dollars | Threshold 0.5 | t* on raw scores | t* after recalibration |
| --- | --- | --- | --- |
| calibrated | 7.61 | 3.99 | 4.00 |
| overconfident | 7.61 | 4.84 | 4.00 |
| underconfident | 7.61 | 5.51 | 4.00 |
| scores too low | 12.85 | 7.01 | 4.00 |
| scores too high | 4.02 | 5.31 | 4.00 |
| square root of p | 4.84 | 5.71 | 4.00 |
| square of p | 10.37 | 5.48 | 4.00 |

With miscalibrated scores t* is no longer the right cut. When scores run too high or as the square root of the probability, 0.5 even beats it. Fitting a logistic recalibration on a separate 10,000 transactions brings the loss back close to the best possible.

## A wrong or estimated model
If the agent keeps following the submitted forecast record while the real forecast is worse, the forecast loses money once true accuracy drops below about 0.61 (symmetric errors). With a short sales history the belief itself is uncertain: from 10 days the agent picks another batch 8% of the time, from 30 days 0.5%.

| Days of sales history | Still picks bake 200 | Mean loss, dollars per day |
| --- | --- | --- |
| 10 | 92.1% | 10.16 |
| 30 | 99.5% | 0.59 |
| 100 | 100.0% | 0.00 |
| 365 | 100.0% | 0.00 |

## Other utility functions and wealth
| Most worth paying, 10,000 savings | phone protection (price 60) | car insurance (price 250) |
| --- | --- | --- |
| linear | 40.00 | 160.00 |
| square root | 40.37 | 219.89 |
| ln (submitted) | 40.74 | 316.76 |
| -1/x | 41.49 | 740.74 |

A ln-utility agent stops buying the car plan above about 12,699 dollars of savings, and would buy the phone plan only below about 636.

## Edge cases
If labels are given as a plain Python list, average_utility returns -10 where the right answer is -5, with no error: the comparison comes from a supplied template line. The submitted posterior returns the prior unchanged for evidence that is impossible under every state.
