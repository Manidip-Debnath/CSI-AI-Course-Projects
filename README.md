![Training an MLP for Nonlinear Binary Classification, Oakland University student project](AI-Projects/Assignment1-MLP-Nonlinear-Classification/assets/banner.gif)

# AI Course Projects

Oakland University. Author: **Manidip Debnath**. Student coursework, not an official university publication. The OU name and logos identify the course only and remain the university's trademarks.

## Projects

| Project | What it does |
|---|---|
| [Assignment 1: MLP for nonlinear classification](AI-Projects/Assignment1-MLP-Nonlinear-Classification/) | A PyTorch network for data a straight line cannot separate, with claim checks and an interactive demo |
| [Assignment 2: build and pre-train a GPT](AI-Projects/Assignment2-NanoGPT/) | A small GPT written from scratch and trained on TinyStories, with claim checks and a run explorer |

## Assignment 2: a GPT from scratch

![Saved sample from the final model being typed out](AI-Projects/Assignment2-NanoGPT/figures/anim/typing.gif)

The final model scores 0.7016 nats per character against 0.7478 for the baseline, but on equal 128-character windows it scores 0.7532: the gain comes from how the score is measured.

[Project page](AI-Projects/Assignment2-NanoGPT/) | [One-page summary](AI-Projects/Assignment2-NanoGPT/docs/SUMMARY.md)

## Assignment 1: what I claimed and what testing showed

| Claim in the submission | What the checks show |
|---|---|
| A linear model reaches about 77% | Holds roughly: 77.0% for a linear network |
| Without standardisation, training is slower and less accurate | Not on this data: 96.0% either way |
| The ring encloses class 0 and the boundary is closed | Not correct: the class 0 region stays open on the left |
| Two layers of 64 are comfortably enough | Holds, and much less is needed |
| Keeping the best epoch adds about one point | The chosen score is optimistic |

[Project page](AI-Projects/Assignment1-MLP-Nonlinear-Classification/) | [One-page summary](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/SUMMARY.md)

## See it

![Boundary forming during training](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/anim/training_64.gif)

*A fresh training run of the submitted 64-64 architecture on an 80/20 split; not the saved submitted weights.*

![Behaviour outside the training data](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/anim/04_outside_data.gif)

![Interactive demo](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/anim/demo_playground.gif)

## When the model should say "don't know"

Skipping the rows where ten networks disagree raised accuracy on the answered rows from 95.2% to 96.3%, while still answering 97.2% of them. Far from the data, disagreement is not enough: 87% of far-away grid points still got a unanimous answer, so the demo also greys out far areas.

![Where the model should not answer](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/anim/11_dont_know.gif)

## Assignment 1 at a glance

| Measure (rerun of the submitted cells) | Value |
|---|---|
| Validation accuracy | 95.50% |
| AUC | 0.9748 |
| Five-fold cross-validation | 95.6% (std. dev. 0.8%) |

The test set has no labels, so test accuracy is unknown.

## Where things are

| What | Link |
|---|---|
| Code | [src/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/src/), [tests/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/tests/) |
| Submitted notebook | [notebook](AI-Projects/Assignment1-MLP-Nonlinear-Classification/submission/assignment1_manidipdeb_notebook.ipynb) |
| Extension notebook | [notebooks/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/notebooks/) |
| Submitted report | [report](AI-Projects/Assignment1-MLP-Nonlinear-Classification/submission/assignment1_manidipdeb_report.pdf) |
| Extension report | [report](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/A1_extension_report.pdf) |
| Slides | [PowerPoint](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/A1_slides.pptx), [PDF](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/A1_slides.pdf) |
| Outputs | [predictions](AI-Projects/Assignment1-MLP-Nonlinear-Classification/submission/assignment1_manidipdeb_predictions.csv), [figures/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/), [results/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/results/) |
| Interactive demo (download, then open) | [demo.html](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/demo.html) |

## Run

From the Assignment 1 folder, with the course data in `data/` (it is not stored here):

```bash
pip install -r requirements.txt
python src/experiments.py
python src/more_experiments.py
pytest -q tests
```

Everything outside `submission/` was added later, with AI assistance (Claude).
