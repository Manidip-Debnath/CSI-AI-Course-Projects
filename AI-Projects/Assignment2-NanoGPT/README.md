<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# Build and Pre-train Your Own GPT

Manidip Debnath, Oakland University. AI course, Assignment 2. Student coursework.

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A small GPT-style language model built from scratch in PyTorch and pre-trained on TinyStories, one character at a time. The submission is kept unchanged; the extension reads its logs, checks its claims and adds a run explorer.

![Assignment 2 at a glance](assets/glance.svg)

![Saved sample from the final model being typed out](figures/anim/typing.gif)

*A saved sample of the final model, replayed. The page does not run the model.*

**Jump to:** [Demo](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Slides](docs/A2_slides.pdf) | [Report](docs/A2_extension_report.pdf) | [Notebook](notebooks/A2_extensions.ipynb) | [Submitted notebook](submission/notebook/nanogpt_pretraining_final_Manidip_Debnath_v5.ipynb) | [Submitted report](submission/report/IEEE_Report_Manidip_Debnath.pdf)

## Held-out test
After the submission, both settings were retrained on a lab GPU and scored on 6,084 stories not used for training or for choosing settings. On equal windows the final model showed no advantage.

| Held-out loss, 3 seeds | Baseline | Final | Final minus baseline, by seed |
| --- | --- | --- | --- |
| Both on 128-character windows | 0.7620 +/- 0.0017 | 0.7637 +/- 0.0033 | -0.0008, +0.0029, +0.0032 |
| Each on its own window | 0.7620 +/- 0.0017 | 0.7111 +/- 0.0041 | -0.0540, -0.0500, -0.0484 |

![Held-out scores](figures/09_heldout.png)

![Samples during training](figures/anim/learning_replay.gif)

*Samples saved while the final setting trained (seed 1337).*

**Try the trained model:** download [`docs/playground.html`](docs/playground.html) and open it in a browser to write stories and view attention. [How the test was run](docs/RETRAIN.md)

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, reports and figures in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: log reading, checks, animations, demo, report, slides and tests |

AI assistance (Claude) was used to build the extension.

## Results
| Item | Loss (nats per character) |
| --- | --- |
| Uniform guess / unigram / bigram | 4.564 / 3.081 / 2.280 |
| Default model, 3,000 steps (target 1.00 or less) | 0.8585 |
| Baseline at the full budget (context 128, batch 32) | 0.7478 |
| Final model (context 256, batch 8) | 0.7016 (perplexity 2.017) |

![Baselines](figures/anim/03_baselines.gif)

## The model
![Architecture](figures/anim/architecture.gif)

## Training
Curves are checkpoint estimates on random validation batches, so their end points differ a little from the final scores.

![Default run](figures/anim/01_default_run.gif)

![Full budget runs](figures/anim/02_full_runs.gif)

![Learning rate schedule](figures/anim/08_schedule.gif)

![All settings](figures/anim/04_all_settings.gif)

## Interactive demo
Download [`docs/demo.html`](docs/demo.html) and open it in a browser. Replay the logged runs, try the temperature slider and count parameters.

![Run explorer](figures/anim/demo.gif)

## Checking the claims
| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| 822,016 default and 838,400 final parameters | Model rebuilt from the notebook cells and counted | Matches |
| Final run uses 1.99e14 FLOPs, within 2e14 | Recomputed: 1.9900e+14 | Matches |
| The causal mask stops a token seeing the future | Changed later characters; earlier outputs moved by 0e+00 | Holds |
| Final setting beats the baseline on three seeds | 0.7060 +/- 0.0039 against 0.7522 +/- 0.0039 | Holds for this score |
| The gain comes from the window length, not a better model | Gain -0.0462 = scoring -0.0516 and model +0.0054 | Adds up (one seed) |
| RoPE is better at 35% of the budget | Welch p = 0.032 | Matches |
| RoPE is worse at the full budget | Welch p = 0.016 | Matches |

## The window-length effect
With equal 128-character windows the final model is not better than the baseline. Its lower score comes from being scored on longer windows.

![Window length effect](figures/anim/05_window_effect.gif)

## RoPE
![RoPE comparison](figures/anim/06_rope.gif)

## Model size
| Model | Parameters | Steps in budget | Loss |
| --- | --- | --- | --- |
| width 96 | 481,344 | 23,887 | 0.7292 |
| width 128 | 838,400 | 14,715 | 0.7016 |
| 6 layers | 1,234,944 | 9,946 | 0.7129 |
| width 192 | 1,847,424 | 7,227 | 0.8142 |

![Model size](figures/anim/07_model_size.gif)

## Limitations
- The checks of the submission read its logged outputs. Retraining was done only for the later held-out test.
- The final setting was chosen by the same validation slice that produces the final score, so that score is a little optimistic.
- The score cuts text into windows of the model's own length, which favours longer contexts.
- The model-size study uses one seed. The window effect was rechecked later with three seeds.
- Three seeds per group is very few for a significance test, and several tests were run without correction.
- TinyStories is simple synthetic English; nothing here says how the choices would do on other text.

## Run
No data or GPU needed for the extension:
```
pip install -r requirements.txt
python src/checks.py
python src/make_figures.py
python src/make_demo.py
python src/make_docs.py
python src/make_notebook.py
pytest -q tests
```
Retraining needs the submitted notebook, a GPU and the TinyStories download it performs.

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original assignment files |
| `src/` | Log reader, checks and generators |
| `results/` | Numbers read from the logs, check results and held-out test |
| `figures/`, `assets/` | Charts, animations and banner |
| `notebooks/` | Executed extension notebook |
| `docs/` | Demo, summary, report, slides, scope and project map |
| `tests/` | Tests |
