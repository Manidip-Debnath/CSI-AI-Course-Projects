# Follow-up experiments

Added after the submission, with AI assistance (Claude). Neither changes the submitted work.

## 1. Is ensemble disagreement better than one network's confidence?

Ten networks, five held-out splits. Each method answers only the points it doubts least.

| Share of points answered | One network's confidence | Ensemble disagreement (vote) | Ensemble average confidence |
| --- | --- | --- | --- |
| 99% | 95.56% | 95.62% | 95.62% |
| 97% | 96.29% | 96.25% | 96.39% |
| 95% | 96.81% | 96.25% | 96.84% |
| 90% | 97.37% | 96.26% | 97.37% |

**Result:** counting votes does not beat one network's own confidence. Ten votes give only a few levels of doubt, and unanimous points cannot be ranked, so it stops improving when more points are skipped. Averaging the ten probabilities is about as good as one network. This says nothing about points far from the data, which have no labels.

## 2. Does adding the distance from the centre close the class 0 region?

Twenty runs each. "Closed" means class 0 does not reach the edge of the box x1 in [-12, 12], x2 in [-10, 10].

| Inputs | Mean best validation accuracy | Closed runs | Class 0 at (-8, 0.5) |
| --- | --- | --- | --- |
| x1, x2 | 95.97% | 3 of 20 | 17 of 20 |
| x1, x2, distance | 96.02% | 8 of 20 | 14 of 20 |

**Result:** not reliably. The region closes more often, but stays open in most runs, and accuracy is unchanged. Training data does not constrain what happens in the empty area.

![Boundary follow-up](../figures/followup_boundary.png)

Reproduce: put `train.csv` and `test.csv` in `data/`, then run `python src/followups.py`.
