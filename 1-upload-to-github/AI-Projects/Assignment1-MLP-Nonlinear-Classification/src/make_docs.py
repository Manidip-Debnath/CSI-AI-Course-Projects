"""README, report, slides and scope/map documents, all filled from results/results.json."""
import json

import style

ROOT = style.ROOT
R = json.loads((ROOT / "results/results.json").read_text())
rep, base, std, sizes = R["reproduction"], R["baselines"], R["standardisation"], R["sizes"]
ck, cv, seeds, bd = R["checkpoint_optimism"], R["cross_validation"], R["seeds"], R["boundary"]


def pc(v):
    return f"{100 * v:.1f}%"


TITLE = "Training an MLP for Nonlinear Binary Classification"
BY = "Manidip Debnath, Oakland University. AI course, Assignment 1. Student coursework."

REPRO = [["Measure", "Submitted report", "Rerun of the submitted cells"],
         ["Validation accuracy", "95.50%", f"{100 * rep['val_accuracy']:.2f}%"],
         ["AUC", "0.9737", f"{rep['auc']:.4f}"],
         ["TN / FP / FN / TP", "304 / 1 / 26 / 269", " / ".join(str(v) for row in rep["confusion"] for v in row)],
         ["Test predictions equal to submitted file", "-", f"{rep['same_as_submitted']} of {rep['test_rows']}"]]

CLAIMS = [["Claim in the submission", "What the checks show"],
          ["A linear model reaches about 77%",
           f"Holds roughly: {pc(sizes['linear']['best_mean'])} for a linear network (10 seeds); logistic regression {pc(base['logistic_x1_x2'])}"],
          ["Without standardisation, training is slower and accuracy noticeably lower",
           f"Not on this data: {pc(std['raw']['best_mean'])} raw against {pc(std['standardised']['best_mean'])} standardised (20 seeds)"],
          ["The ring encloses class 0 and the boundary is closed",
           "Not correct: the data has a gap on the left and the class 0 region stays open there"],
          ["Two layers of 64 are comfortably enough",
           f"Holds, and much less is needed: 8 units reach {pc(sizes['8']['best_mean'])}"],
          ["Keeping the best epoch adds about one point",
           f"The chosen score is optimistic: {pc(ck['validation_mean'])} on validation, {pc(ck['holdout_mean'])} on untouched data"]]

SIZES = [["Hidden units", "Parameters", "Mean accuracy", "Std. dev."]] + [
    [k, f"{v['parameters']:,}", pc(v["best_mean"]), pc(v["best_sd"])] for k, v in sizes.items()]

MORE = [
    f"Five-fold cross-validation: {pc(cv['mean'])} (std. dev. {pc(cv['sd'])}).",
    f"With the inputs multiplied by 100, the median first epoch at 94% rises from {std['raw']['median_epoch_94']:.0f} "
    f"to {std['raw_times_100']['median_epoch_94']:.0f}: scale matters when it is far from 1.",
    f"Logistic regression with squared and product terms reaches {pc(base['logistic_quadratic'])}.",
    f"Twenty seeds agree on {seeds['test_rows_all_agree']:,} of 1,500 test rows.",
    f"At (-8, 0.5), far outside the data, the reproduced model says class 0; {seeds['class0_at_minus8']} of 20 seeds agree.",
    "Tanh does as well as ReLU; with no activation the network is only a linear model.",
]
LIMITS = ["One synthetic two-feature dataset; nothing here shows how the method does elsewhere.",
          "The test set has no labels, so test accuracy is unknown.",
          "Comparisons between settings use validation accuracy at the best epoch, so absolute values are a little optimistic.",
          "Most comparisons use 10 or 20 seeds and no significance test."]

M = json.loads((ROOT / "results/more_results.json").read_text())
mods, noise, cal, dis, small = M["models"], M["label_noise"], M["calibration"], M["disagreement"], M["small_networks"]
FOLLOW = [["Question", "Result"],
          ["Where do 20 networks disagree?",
           f"{pc(dis['any_disagreement_inside_box'])} of grid points inside the training range box, {pc(dis['any_disagreement_outside_box'])} outside"],
          ["Does temperature scaling help calibration?",
           f"No clear gain: calibration error {cal['before']['ece']:.3f} before, {cal['after']['ece']:.3f} after (300 held-back rows)"],
          ["Do other models do better?",
           "No clear difference over 10 splits: " + ", ".join(f"{k} {pc(v['mean'])}" for k, v in mods.items())],
          ["What if training labels are wrong?",
           f"Little change: {pc(noise['0.00']['mean'])} with none flipped, {pc(noise['0.30']['mean'])} with 30% flipped at random"],
          ["How small can it be?",
           f"Single runs: 2, 4 and 8 units give {pc(small['2'])}, {pc(small['4'])}, {pc(small['8'])}; "
           f"over 10 seeds 2 units averaged {pc(sizes['2']['best_mean'])}"]]

DK = json.loads((ROOT / "results/abstain.json").read_text())["rules"]
ABSTAIN = [["Rule", "Rows answered", "Accuracy on answered", "Accuracy on skipped"]] + [
    [k.capitalize(), pc(v["coverage"]), pc(v["accuracy_answered"]),
     "-" if v["accuracy_abstained"] is None else pc(v["accuracy_abstained"])] for k, v in DK.items()]

# ---------------- README ----------------
readme = f"""<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# {TITLE}

{BY}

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
{style.md_table(REPRO)}

The AUC differs slightly because the submission approximated it with 200 thresholds.

## Checking the claims
{style.md_table(CLAIMS)}

![Baselines](figures/anim/01_baselines.gif)

![Standardisation](figures/anim/02_scaling.gif)

![Network size](figures/anim/03_sizes.gif)

## Outside the training data
The dashed box is the range of the training data. Colours far outside it are extrapolation.

![Behaviour outside the data](figures/anim/04_outside_data.gif)

## More results
""" + "\n".join(f"- {m}" for m in MORE) + f"""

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
""" + "\n".join(f"- {m}" for m in LIMITS) + """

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
"""
(ROOT / "README.md").write_text(readme)

(ROOT / "docs/SCOPE.md").write_text("""# Scope

**In scope**
- Rerunning the submitted model and comparing it with the submitted numbers and predictions.
- Testing the submission's claims: linear baseline, standardisation, boundary shape, network size, best-epoch selection.
- A browser demo.

**Out of scope**
- Changing the submitted files or the submitted predictions.
- Test-set accuracy (there are no test labels).
- Any claim about other datasets.

**Data.** `train.csv`, `test.csv` and the starter notebook are course material and are not included. The submitted notebook contains the course's download link; check that you have permission before making this repository public.
""")
(ROOT / "docs/PROJECT_MAP.md").write_text("""# Project map

```
data/ (not stored)
  -> src/mlp.py            model, training, rerun of the submitted cells
  -> src/experiments.py    -> results/results.json, *.npz, model.pt
  -> src/more_experiments.py -> results/more_results.json, figures/06-10, training.gif
  -> src/make_figures.py   -> figures/
  -> src/make_demo.py      -> docs/demo.html   (from src/demo_template.html)
  -> src/make_docs.py      -> README.md, docs/report, slides, scope, map
  -> src/make_notebook.py  -> notebooks/A1_extensions.ipynb
src/make_banner.py -> assets/banner.png
src/animate.py     -> assets/banner.gif, figures/anim/
assets/pipeline.dot -> assets/pipeline.png
submission/        original files, never written to
tests/             run without the course data
```
""")

# ---------------- report ----------------
style.report(ROOT / "docs/A1_extension_report.pdf", TITLE + ": extension report", BY + " AI assistance (Claude) was used to build the extension.", [
    ("Question", ["Do the results of Assignment 1 reproduce, and do its explanations hold when tested?",
                  "Data: 3,000 labelled and 1,500 unlabelled points with two features."], None, []),
    ("Reproduction", ["The data, model and training cells of the submitted notebook were run unchanged."], REPRO, []),
    ("Claims checked", ["Each statement was tested with the same training procedure."], CLAIMS, []),
    ("Baselines", [MORE[2]], None, ["01_baselines.png"]),
    ("Standardisation", [MORE[1]], None, ["02_scaling.png"]),
    ("Network size", ["Ten seeds per size, each with its own split."], SIZES, ["03_sizes.png"]),
    ("Outside the training data", [MORE[4], "A high probability far from the data is not evidence that the answer is right."], None,
     ["04_outside_data.png"]),
    ("Other results", [MORE[0], MORE[3], MORE[5]], None, ["05_reliability.png"]),
    ("Follow-up experiments", ["Added after the claim checks; same data. Label-noise results use the last epoch."], FOLLOW,
     ["06_disagreement.png"]),
    ("Calibration and other models", ["Temperature was fitted on 300 validation rows and checked on the other 300."], None,
     ["07_calibration.png", "08_models.png"]),
    ("Label noise and small networks", ["The small-network panels are one run each."], None,
     ["09_label_noise.png", "10_small_networks.png"]),
    ("When to say \"don't know\"", ["Ten networks, five held-out test splits of 600 rows.",
                                    "Disagreement finds likely errors. Distance does not improve accuracy on data like the training data; "
                                    "it is a guard for unfamiliar inputs."], ABSTAIN, ["11_dont_know.png"]),
    ("Limitations", LIMITS, None, []),
])

# ---------------- slides ----------------
d = style.Deck()
d.title_slide("Manidip Debnath  |  Oakland University  |  AI course, Assignment 1")
d.bullets("The problem", ["Two features, two balanced classes", "Class 1 wraps around class 0, with a gap on one side",
                          "A straight line cannot separate them"],
          [(pc(base["logistic_x1_x2"]), "logistic regression"), (pc(rep["val_accuracy"]), "MLP")])
d.image("Pipeline", ROOT / "assets/pipeline.png")
d.table("The submission reproduces", REPRO)
d.table("Claims checked", [["Claim", "Finding"],
                           ["Linear model about 77%", "Holds roughly"],
                           ["Standardisation matters here", "No measurable gain"],
                           ["Boundary is closed", "No: open on the left"],
                           ["64-64 is enough", "Yes; 8 units also work"],
                           ["Best-epoch score", "Slightly optimistic"]])
d.chart("A line is not enough", "01_baselines.png")
d.chart("Standardisation", "02_scaling.png", "Raw inputs here already have a spread close to 1")
d.chart("How small can the network be?", "03_sizes.png")
d.chart("Outside the training data", "04_outside_data.png", "Dashed box: range of the training data")
d.image("Where 20 networks disagree", ROOT / "figures/06_disagreement.png")
d.image("Calibration: temperature scaling did not clearly help", ROOT / "figures/07_calibration.png")
d.image("Other models: no clear difference", ROOT / "figures/08_models.png")
d.image("Randomly flipped labels", ROOT / "figures/09_label_noise.png")
d.image("Small networks", ROOT / "figures/10_small_networks.png")
d.table("When to say \"don't know\"", ABSTAIN, "Disagreement finds likely errors; distance guards against unfamiliar inputs")
d.image("Grey: the model does not know", ROOT / "figures/11_dont_know.png")
d.image("Interactive demo", ROOT / "figures/demo_playground.png")
d.bullets("Limitations", LIMITS)
d.bullets("Takeaways", ["A small nonlinear network solves what a line cannot", "Test an explanation before writing it down",
                        "Plot beyond the data to see what the model really learned"],
          [(pc(cv["mean"]), "5-fold cross-validation"), (f"{rep['same_as_submitted']:,}", "test predictions reproduced")])
d.save(ROOT / "docs/A1_slides.pptx")
print("docs written")
