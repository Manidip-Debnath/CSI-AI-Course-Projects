<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# Deciding Under Uncertainty with Expected Utility

Manidip Debnath, Oakland University. AI course, Assignment 4. Student coursework.

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

Maximum expected utility, Bayes' rule, the value of information, cost-based thresholds and risk attitude. The submission is kept unchanged; the extension runs its code, tests its claims further and adds a playground.

![Assignment 4 at a glance](assets/glance.svg)

![The best batch changes as the belief about demand changes](figures/anim/bakery_belief.gif)

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A4_extensions.ipynb) | [Slides](docs/A4_slides.pdf) | [Report](docs/A4_extension_report.pdf) | [Submitted notebook](submission/notebook/Debnath_DUU_1_Notebook.ipynb) | [Submitted report](submission/report/Debnath_DUU_2_Report.pdf)

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, report and output figures in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, follow-up experiments, animations, playground, report, slides and tests |

AI assistance (Claude) was used to build the extension.

## Results
| Measure (submitted work) | Value |
| --- | --- |
| Expected profit of baking 100 / 200 / 300 | 300 / 450 / 350 dollars |
| Policy after a low / medium / high forecast | bake 100 / 200 / 300 |
| Value of the forecast / better forecast / perfect information | 22 / 95.5 / 120 dollars per day |
| Fraud threshold t* | 0.10 |
| Average utility at t* / at 0.5 | -4.170 / -7.208 dollars per transaction |
| Most a ln-utility agent pays for phone / car insurance | 40.74 / 316.76 dollars |
| Braking threshold; value of the camera | 0.0204; 2.34 |

## Checking the claims
| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| t* saves about 30,380 dollars per 10,000 transactions | 1,000 samples: middle 36,330, 95% between 30,199 and 42,081; expected 36,213 | Right for that sample, low as an estimate |
| The best threshold on data is close to t* | Best-on-data threshold ranges from 0.070 to 0.145 (95%) | Holds |
| The rule is only as good as the calibration of the score | Scores too low: loss per transaction 7.01 against 3.99 | Holds, now measured |
| Information is never worth less than zero | Only if the forecast record is right: trusting a useless forecast loses 83 dollars a day | Holds with that condition |
| A forecast has no value below about 0.57 accuracy and pays for itself from about 0.71 | Starts at 0.5715; worth 30 dollars from 0.7050 | Reproduced (0.705 rounds to 0.71) |
| A risk-averse agent buys car insurance but not phone protection | True for ln up to 12,699 dollars of savings; a square-root agent pays only 220 for the car plan | Depends on utility and wealth |
| Camera value peaks at the threshold (6.85) | Exact peak 6.857 | Holds; rounds to 6.86 |

## Is the fraud saving typical?
![Average utility as the threshold moves](figures/anim/threshold_sweep.gif)

![Savings across 1,000 simulated samples](figures/anim/fraud_seeds.gif)

The submitted simulation is one sample. Its saving of 30,380 dollars is below the middle of 1,000 samples (36,330); t* beat 0.5 in 1,000 of them. Choosing the threshold that looked best on one sample did slightly worse on average than using the formula (-4.017 against -3.993 dollars per transaction).

## When the scores are not calibrated
![Loss per transaction under miscalibrated scores](figures/anim/miscalibration.gif)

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

## When the agent's model is wrong
![Value of a forecast when the agent knows or does not know its accuracy](figures/anim/forecast_value.gif)

If the agent keeps following the submitted forecast record while the real forecast is worse, the forecast loses money once true accuracy drops below about 0.61 (symmetric errors). With a short sales history the belief itself is uncertain: from 10 days the agent picks another batch 8% of the time, from 30 days 0.5%.

| Days of sales history | Still picks bake 200 | Mean loss, dollars per day |
| --- | --- | --- |
| 10 | 92.1% | 10.16 |
| 30 | 99.5% | 0.59 |
| 100 | 100.0% | 0.00 |
| 365 | 100.0% | 0.00 |

## Risk and insurance
![Most worth paying for car insurance as savings grow](figures/anim/insurance.gif)

| Most worth paying, 10,000 savings | phone protection (price 60) | car insurance (price 250) |
| --- | --- | --- |
| linear | 40.00 | 160.00 |
| square root | 40.37 | 219.89 |
| ln (submitted) | 40.74 | 316.76 |
| -1/x | 41.49 | 740.74 |

A ln-utility agent stops buying the car plan above about 12,699 dollars of savings, and would buy the phone plan only below about 636.

## The braking car
![Braking decision and value of the camera as the chance of a pedestrian changes](figures/anim/car_camera.gif)

## Edge cases
If labels are given as a plain Python list, average_utility returns -10 where the right answer is -5, with no error: the comparison comes from a supplied template line. The submitted posterior returns the prior unchanged for evidence that is impossible under every state.

## Playground
![The playground in use: bakery, fraud threshold and insurance](figures/anim/demo.gif)

*A recording of the browser playground, a JavaScript copy of the formulas.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser to move the sliders yourself.

## Limitations
- All transactions, utilities and probabilities are simulated or made up.
- The miscalibration cases are chosen distortions, not a real model; logistic recalibration matches several of them exactly, which favours it.
- The wrong-forecast curve assumes errors split equally between the two wrong answers.
- The submitted report mentions 4,813 randomized checks; their code was not in the files, so they were not re-run. The tests here use their own random problems.
- The browser demo is a JavaScript copy of the formulas, not the submitted Python.

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py      # under a minute
python src/make_figures.py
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
