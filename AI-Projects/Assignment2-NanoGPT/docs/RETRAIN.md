# Retraining kit: a fair test, attention viewer, playground and learning replay

Added after the submission, with AI assistance (Claude). It does not change the submitted work.

## Result
Run on 30 November 2026 on an NVIDIA RTX PRO 6000 Blackwell Max-Q (PyTorch 2.15.0). Scores are in [`results/heldout/scores.json`](../results/heldout/scores.json); 6,084 held-out stories, none an exact repeat of a training story.

| Held-out loss, 3 seeds | Baseline | Final | Final minus baseline, by seed |
| --- | --- | --- | --- |
| Both on 128-character windows | 0.7620 +/- 0.0017 | 0.7637 +/- 0.0033 | -0.0008, +0.0029, +0.0032 |
| Each on its own window | 0.7620 +/- 0.0017 | 0.7111 +/- 0.0041 | -0.0540, -0.0500, -0.0484 |

On equal windows the gap is too small to separate with three seeds. This does not prove the two settings are identical. These losses come from different text than the submitted scores, so do not compare them directly.

## What it does
| Item | How |
| --- | --- |
| Fair test | Retrains the baseline and final settings with 3 seeds each, then scores both on text not used for training or for choosing settings |
| Same window | Scores both on 128-character windows, and also on each model's own window |
| Playground | Writes `playground.html`, which runs the final model in the browser |
| Attention viewer | In the same page: click a character to see which earlier ones got attention |
| Learning replay | In the same page: samples saved during training, from step 0 to the end |

The held-out text is bytes 40-45 MB of the TinyStories training file. The submission trained on the first 40 MB and chose settings on the validation file. Stories that repeat a training story exactly are dropped.

## Run it again
In Colab, open [`notebooks/A2_retrain_colab.ipynb`](../notebooks/A2_retrain_colab.ipynb), choose a GPU and upload the kit when asked. On a machine with the project folder and a GPU, run `python src/retrain.py`.

## Reading the result
`window_128` compares the two with equal windows. A negative `final_minus_baseline_by_seed` means the final model did better for that seed.
