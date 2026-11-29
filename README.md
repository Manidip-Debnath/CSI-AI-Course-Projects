![Training an MLP for Nonlinear Binary Classification, Oakland University student project](Assignment1-MLP-Nonlinear-Classification/assets/banner.png)

# AI Course Projects

Oakland University. Author: **Manidip Debnath**. Student coursework, not an official university publication. The OU name and logos identify the course only and remain the university's trademarks.

## Projects

| Project | What it does |
|---|---|
| [Assignment 1: MLP for nonlinear classification](Assignment1-MLP-Nonlinear-Classification/) | A PyTorch network for data a straight line cannot separate, with claim checks and an interactive demo |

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
| Original submission | [submission/](Assignment1-MLP-Nonlinear-Classification/submission/) |
| Source code | [src/](Assignment1-MLP-Nonlinear-Classification/src/) |
| Extension report and slides | [docs/](Assignment1-MLP-Nonlinear-Classification/docs/) |
| Extension notebook | [notebooks/](Assignment1-MLP-Nonlinear-Classification/notebooks/) |
| Interactive demo (download, then open) | [demo.html](Assignment1-MLP-Nonlinear-Classification/docs/demo.html) |

## Run

From the Assignment 1 folder, with the course data in `data/` (it is not stored here):

```bash
pip install -r requirements.txt
python src/experiments.py
pytest -q tests
```

Each project keeps the submitted files in its own `submission/` folder. Everything outside it was added later, with AI assistance (Claude).
