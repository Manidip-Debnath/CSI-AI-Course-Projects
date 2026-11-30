<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# Training an MLP for Nonlinear Binary Classification

Manidip Debnath, Oakland University. AI course, Assignment 1. Student coursework.

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A PyTorch network separates two classes that a straight line cannot. The submission is kept unchanged; the extension reruns it, tests its claims and adds an interactive demo.

![Assignment 1 at a glance](assets/glance.svg)

![A 64-64 network learning the data](figures/anim/training_64.gif)

*A fresh training run of the submitted 64-64 architecture on an 80/20 split; not the saved submitted weights.*

**Jump to:** [Demo](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Slides](docs/A1_slides.pdf) | [Report](docs/A1_extension_report.pdf) | [Notebook](notebooks/A1_extensions.ipynb)

**Follow-up experiments:** [does ensemble disagreement help, and can the boundary be closed?](docs/FOLLOWUPS.md)

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, report, predictions and figures in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: experiments, demo, report, slides, notebook, tests and documentation |

AI assistance (Claude) was used to build the extension.

## Pipeline
<p align="center"><img src="figures/anim/pipeline.gif" alt="Pipeline diagram" width="100%"></p>

## Interactive demo
Download [`docs/demo.html`](docs/demo.html) and open it in a browser. It needs no server or internet connection.

- **Trained network:** point at the map to read the probability. Areas far from the training data are greyed out as "don't know".
- **Compare and replay:** train two networks side by side, replay training epoch by epoch and see what each first-layer unit responds to.
- **Train it yourself:** change layers, units, activation and learning rate, and watch the boundary form on synthetic points, your own clicks or your own CSV.

<p align="center"><img src="figures/anim/demo_playground.gif" alt="Demo playground" width="80%"></p>

## Reproducing the submission
| Measure | Submitted report | Rerun of the submitted cells |
| --- | --- | --- |
| Validation accuracy | 95.50% | 95.50% |
| AUC | 0.9737 | 0.9748 |
| TN / FP / FN / TP | 304 / 1 / 26 / 269 | 304 / 1 / 26 / 269 |
| Test predictions equal to submitted file | - | 1500 of 1500 |

The AUC differs slightly because the submission approximated it with 200 thresholds.

## Checking the claims
| Claim in the submission | What the checks show |
| --- | --- |
| A linear model reaches about 77% | Holds roughly: 77.0% for a linear network (10 seeds); logistic regression 74.7% |
| Without standardisation, training is slower and accuracy noticeably lower | Not on this data: 96.0% raw against 96.0% standardised (20 seeds) |
| The ring encloses class 0 and the boundary is closed | Not correct: the data has a gap on the left and the class 0 region stays open there |
| Two layers of 64 are comfortably enough | Holds, and much less is needed: 8 units reach 95.6% |
| Keeping the best epoch adds about one point | The chosen score is optimistic: 96.3% on validation, 95.4% on untouched data |

![Baselines](figures/anim/01_baselines.gif)

![Standardisation](figures/anim/02_scaling.gif)

![Network size](figures/anim/03_sizes.gif)

## Outside the training data
The dashed box is the range of the training data. Colours far outside it are extrapolation.

![Behaviour outside the data](figures/anim/04_outside_data.gif)

## More results
- Five-fold cross-validation: 95.6% (std. dev. 0.8%).
- With the inputs multiplied by 100, the median first epoch at 94% rises from 1 to 10: scale matters when it is far from 1.
- Logistic regression with squared and product terms reaches 94.0%.
- Twenty seeds agree on 1,438 of 1,500 test rows.
- At (-8, 0.5), far outside the data, the reproduced model says class 0; 17 of 20 seeds agree.
- Tanh does as well as ReLU; with no activation the network is only a linear model.

![Reliability of the probabilities](figures/anim/05_reliability.gif)

## Follow-up experiments
| Question | Result |
|---|---|
| Where do 20 networks disagree? | On 10.7% of grid points inside the training range box and 18.0% outside it |
| Does temperature scaling improve calibration? | No clear gain: calibration error rose from 0.027 to 0.032, log loss barely moved (300 held-back rows) |
| Do other models do better? | No clear difference: MLP 95.5%, 15 nearest neighbours 95.5%, RBF SVM 95.4%, random forest 95.1% (10 splits) |
| What if training labels are wrong? | Little change: 95.5% with none flipped, 95.3% with 30% flipped at random (last epoch, clean rows) |
| How small can it be? | Single runs with 2, 4 and 8 units reach 96.0% to 97.0%, but over 10 seeds 2 units averaged only 86.0% |

![Disagreement between networks](figures/anim/06_disagreement.gif)

![Boundary forming during training](figures/training.gif)

*The animation shows a small network (two layers of 8 units), not the submitted 64-unit one.*

Other plots: [calibration](figures/anim/07_calibration.gif), [models](figures/anim/08_models.gif), [label noise](figures/anim/09_label_noise.gif), [small networks](figures/anim/10_small_networks.gif). Code: [`src/more_experiments.py`](src/more_experiments.py).

## When to say "don't know"
Ten networks, five held-out test splits of 600 rows each.

| Rule | Rows answered | Accuracy on answered | Accuracy on skipped |
|---|---|---|---|
| Answer everything | 100% | 95.2% | - |
| Skip if the networks disagree | 97.2% | 96.3% | 58.3% |
| Skip if far from the training data | 98.8% | 95.2% | 97.3% |
| Skip if either | 96.2% | 96.2% | 69.6% |

Disagreement picks out rows that are likely to be wrong. The distance rule does not improve accuracy on data like the training data; it is a guard for unfamiliar inputs, where there are no labels to measure it. It matters because 87% of far-away grid points get the same answer from all ten networks.

![Where the model says it does not know](figures/anim/11_dont_know.gif)

## Limitations
- One synthetic two-feature dataset; nothing here shows how the method does elsewhere.
- The test set has no labels, so test accuracy is unknown.
- Comparisons between settings use validation accuracy at the best epoch, so absolute values are a little optimistic.
- Most comparisons use 10 or 20 seeds and no significance test.

## Run
`train.csv` and `test.csv` are course material and are not stored here. Put them in `data/` (or set `A1_DATA`).
```
pip install -r requirements.txt
python src/experiments.py
python src/more_experiments.py
python src/abstain.py
python src/make_figures.py
python src/animate.py
python src/make_demo.py
python src/make_docs.py
pytest -q tests
```

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original assignment files |
| `src/` | Model, experiments and generators |
| `notebooks/A1_extensions.ipynb` | Executed extension notebook |
| `results/`, `figures/` | Numbers and plots |
| `docs/` | Demo, report, slides, scope, project map, test report |
| `tests/` | Tests that run without the course data |
