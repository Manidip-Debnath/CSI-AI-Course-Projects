# Deciding Under Uncertainty with Expected Utility: one-page summary

Manidip Debnath, Oakland University. AI course, Assignment 4. Student coursework.

| Measure (submitted work) | Value |
| --- | --- |
| Expected profit of baking 100 / 200 / 300 | 300 / 450 / 350 dollars |
| Policy after a low / medium / high forecast | bake 100 / 200 / 300 |
| Value of the forecast / better forecast / perfect information | 22 / 95.5 / 120 dollars per day |
| Fraud threshold t* | 0.10 |
| Average utility at t* / at 0.5 | -4.170 / -7.208 dollars per transaction |
| Most a ln-utility agent pays for phone / car insurance | 40.74 / 316.76 dollars |
| Braking threshold; value of the camera | 0.0204; 2.34 |

**Main follow-up findings.** The submitted simulation is one sample. Its saving of 30,380 dollars is below the middle of 1,000 samples (36,330); t* beat 0.5 in 1,000 of them. Choosing the threshold that looked best on one sample did slightly worse on average than using the formula (-4.017 against -3.993 dollars per transaction). If the agent keeps following the submitted forecast record while the real forecast is worse, the forecast loses money once true accuracy drops below about 0.61 (symmetric errors). With a short sales history the belief itself is uncertain: from 10 days the agent picks another batch 8% of the time, from 30 days 0.5%.

| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| t* saves about 30,380 dollars per 10,000 transactions | 1,000 samples: middle 36,330, 95% between 30,199 and 42,081; expected 36,213 | Right for that sample, low as an estimate |
| The best threshold on data is close to t* | Best-on-data threshold ranges from 0.070 to 0.145 (95%) | Holds |
| The rule is only as good as the calibration of the score | Scores too low: loss per transaction 7.01 against 3.99 | Holds, now measured |
| Information is never worth less than zero | Only if the forecast record is right: trusting a useless forecast loses 83 dollars a day | Holds with that condition |
| A forecast has no value below about 0.57 accuracy and pays for itself from about 0.71 | Starts at 0.5715; worth 30 dollars from 0.7050 | Reproduced (0.705 rounds to 0.71) |
| A risk-averse agent buys car insurance but not phone protection | True for ln up to 12,699 dollars of savings; a square-root agent pays only 220 for the car plan | Depends on utility and wealth |
| Camera value peaks at the threshold (6.85) | Exact peak 6.857 | Holds; rounds to 6.86 |

## Limitations
- All transactions, utilities and probabilities are simulated or made up.
- The miscalibration cases are chosen distortions, not a real model; logistic recalibration matches several of them exactly, which favours it.
- The wrong-forecast curve assumes errors split equally between the two wrong answers.
- The submitted report mentions 4,813 randomized checks; their code was not in the files, so they were not re-run. The tests here use their own random problems.
- The browser demo is a JavaScript copy of the formulas, not the submitted Python.
