![Training an MLP for Nonlinear Binary Classification, Oakland University student project](AI-Projects/Assignment1-MLP-Nonlinear-Classification/assets/banner.png)

# AI Course Projects

Oakland University. Author: **Manidip Debnath**. Student coursework, not an official university publication. The OU name and logos identify the course only and remain the university's trademarks.

## Projects

| Project | What it does |
|---|---|
| [Assignment 1: MLP for nonlinear classification](AI-Projects/Assignment1-MLP-Nonlinear-Classification/) | A PyTorch network for data a straight line cannot separate, with claim checks and an interactive demo |

## Assignment 1 at a glance

| Measure (rerun of the submitted cells) | Value |
|---|---|
| Validation accuracy | 95.50% |
| AUC | 0.9748 |
| Five-fold cross-validation | 95.6% (std. dev. 0.8%) |
| Linear network, 10 seeds | 77.0% |

The test set has no labels, so test accuracy is unknown. The data is one synthetic two-feature set.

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
| Banner and logos | [assets/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/assets/) |
| Interactive demo (download, then open) | [demo.html](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/demo.html) |

## Run

From the Assignment 1 folder, with the course data in `data/` (it is not stored here):

```bash
pip install -r requirements.txt
python src/experiments.py
pytest -q tests
```

Each project keeps the submitted files in its own `submission/` folder. Everything outside it was added later, with AI assistance (Claude).
