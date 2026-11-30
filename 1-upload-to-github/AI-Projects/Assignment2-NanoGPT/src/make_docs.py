"""README, summary, scope, project map, report and slides, filled from results/."""
import json

import style

ROOT = style.ROOT
R = json.loads((ROOT / "results/runs.json").read_text())
C = json.loads((ROOT / "results/checks.json").read_text())
F, W = R["final"], C["window"]
NB = "submission/notebook/nanogpt_pretraining_final_Manidip_Debnath_v5.ipynb"
TITLE = "Build and Pre-train Your Own GPT"
BY = "Manidip Debnath, Oakland University. AI course, Assignment 2. Student coursework."


def pm(r, side):
    return f"{r['mean_' + side]:.4f} +/- {r['sd_' + side]:.4f}"


RESULTS = [["Item", "Loss (nats per character)"],
           ["Uniform guess / unigram / bigram", " / ".join(f"{R['baselines'][k]:.3f}" for k in ["uniform", "unigram", "bigram"])],
           ["Default model, 3,000 steps (target 1.00 or less)", f"{R['default_loss']:.4f}"],
           ["Baseline at the full budget (context 128, batch 32)", f"{F['T128 bs32 (baseline)']:.4f}"],
           ["Final model (context 256, batch 8)", f"{F['T256 bs8']:.4f} (perplexity {C['perplexity']:.3f})"]]
CLAIMS = [["Statement in the submission", "Check", "Verdict"],
          ["822,016 default and 838,400 final parameters", "Model rebuilt from the notebook cells and counted", "Matches"],
          ["Final run uses 1.99e14 FLOPs, within 2e14", f"Recomputed: {C['compute']['T256 bs8']['flops']:.4e}", "Matches"],
          ["The causal mask stops a token seeing the future", "Changed later characters; earlier outputs moved by "
           f"{C['causality']['earlier_positions_max_change']:.0e}", "Holds"],
          ["Final setting beats the baseline on three seeds", f"{pm(C['seeds'], 'b')} against {pm(C['seeds'], 'a')}", "Holds for this score"],
          ["The gain comes from the window length, not a better model",
           f"Gain {W['reported_gain']:+.4f} = scoring {W['from_scoring']:+.4f} and model {W['from_model']:+.4f}", "Adds up (one seed)"],
          ["RoPE is better at 35% of the budget", f"Welch p = {C['rope35']['p']:.3f}", "Matches"],
          ["RoPE is worse at the full budget", f"Welch p = {C['ropefull']['p']:.3f}", "Matches"]]
SIZE = [["Model", "Parameters", "Steps in budget", "Loss"]] + [
    [n, f"{C['compute'][k]['params']:,}", f"{C['compute'][k]['steps']:,}", f"{F[k]:.4f}"] for n, k in
    [("width 96", "T256 bs8 d96"), ("width 128", "T256 bs8"), ("6 layers", "T256 bs8 L6"), ("width 192", "T256 bs8 d192")]]
LIMITS = ["The checks of the submission read its logged outputs. Retraining was done only for the later held-out test.",
          "The final setting was chosen by the same validation slice that produces the final score, so that score is a little optimistic.",
          "The score cuts text into windows of the model's own length, which favours longer contexts.",
          "The model-size study uses one seed. The window effect was rechecked later with three seeds.",
          "Three seeds per group is very few for a significance test, and several tests were run without correction.",
          "TinyStories is simple synthetic English; nothing here says how the choices would do on other text."]


H = json.loads((ROOT / "results/heldout/scores.json").read_text())


def heldout_row(label, key):
    s = H["summary"][key]
    return [label] + [f"{s[n]['mean']:.4f} +/- {s[n]['sd']:.4f}" for n in ("baseline", "final")] + [
        ", ".join(f"{g:+.4f}" for g in s["final_minus_baseline_by_seed"])]


HELD = [["Held-out loss, 3 seeds", "Baseline", "Final", "Final minus baseline, by seed"],
        heldout_row("Both on 128-character windows", "window_128"), heldout_row("Each on its own window", "own_window")]
HELD_TEXT = (f"After the submission, both settings were retrained on a lab GPU and scored on {H['held_out']['held_stories']:,} stories "
             "not used for training or for choosing settings. On equal windows the final model showed no advantage.")


def md(rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [rows[0], ["---"] * len(rows[0])] + rows[1:])


def img(name, alt):
    return f"![{alt}](figures/anim/{name}.gif)"


readme = f"""<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# {TITLE}

{BY}

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A small GPT-style language model built from scratch in PyTorch and pre-trained on TinyStories, one character at a time. The submission is kept unchanged; the extension reads its logs, checks its claims and adds a run explorer.

![Assignment 2 at a glance](assets/glance.svg)

{img('typing', 'Saved sample from the final model being typed out')}

*A saved sample of the final model, replayed. The page does not run the model.*

**Jump to:** [Demo](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Slides](docs/A2_slides.pdf) | [Report](docs/A2_extension_report.pdf) | [Notebook](notebooks/A2_extensions.ipynb) | [Submitted notebook]({NB}) | [Submitted report](submission/report/IEEE_Report_Manidip_Debnath.pdf)

## Held-out test
{HELD_TEXT}

{md(HELD)}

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
{md(RESULTS)}

{img('03_baselines', 'Baselines')}

## The model
{img('architecture', 'Architecture')}

## Training
Curves are checkpoint estimates on random validation batches, so their end points differ a little from the final scores.

{img('01_default_run', 'Default run')}

{img('02_full_runs', 'Full budget runs')}

{img('08_schedule', 'Learning rate schedule')}

{img('04_all_settings', 'All settings')}

## Interactive demo
Download [`docs/demo.html`](docs/demo.html) and open it in a browser. Replay the logged runs, try the temperature slider and count parameters.

{img('demo', 'Run explorer')}

## Checking the claims
{md(CLAIMS)}

## The window-length effect
With equal 128-character windows the final model is not better than the baseline. Its lower score comes from being scored on longer windows.

{img('05_window_effect', 'Window length effect')}

## RoPE
{img('06_rope', 'RoPE comparison')}

## Model size
{md(SIZE)}

{img('07_model_size', 'Model size')}

## Limitations
""" + "\n".join(f"- {x}" for x in LIMITS) + """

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
"""
(ROOT / "README.md").write_text(readme)
(ROOT / "docs/SUMMARY.md").write_text(f"""# {TITLE}: one-page summary

{BY}

{md(RESULTS)}

**Main finding.** The final model scores {F['T256 bs8']:.4f} against {F['T128 bs32 (baseline)']:.4f} for the baseline, but on equal 128-character windows it scores {R['window']['T256 bs8 (winner) (256)'][2]:.4f} against {R['window']['T128 bs32 (baseline) (128)'][2]:.4f}. The gain is a property of the score.

{md(CLAIMS)}

## Held-out test
{HELD_TEXT}

{md(HELD)}

## Limitations
""" + "\n".join(f"- {x}" for x in LIMITS) + "\n")
(ROOT / "docs/SCOPE.md").write_text("""# Scope

**In scope:** reading the logged results, checking arithmetic, statistics and code properties on a CPU, charts, demo and documents.

**Added later:** one held-out retraining test, run on a lab GPU (see RETRAIN.md).

**Out of scope:** changing the submitted files, other new language-model results.

**Before making this public:** the submitted notebook contains the course's assignment text and solutions. Check the course rules.
""")
(ROOT / "docs/PROJECT_MAP.md").write_text("""# Project map

```
submission/notebook (never written to)
  -> src/extract.py      -> results/runs.json
  -> src/model.py        classes loaded from the notebook cells
  -> src/checks.py       -> results/checks.json
  -> src/make_figures.py -> figures/, figures/anim/, assets/
  -> src/make_demo.py    -> docs/demo.html (from src/demo_template.html)
  -> src/make_docs.py    -> README.md, docs/
  -> src/make_notebook.py -> notebooks/A2_extensions.ipynb
tests/
```
""")

style.report(ROOT / "docs/A2_extension_report.pdf", TITLE + ": extension report", BY + " AI assistance (Claude) was used to build the extension.", [
    ("Question", ["Do the numbers and explanations of Assignment 2 hold up against its own logs and code?"], None, []),
    ("Results", ["Read from the saved outputs of the submitted notebook."], RESULTS, ["03_baselines.png"]),
    ("Training", ["Logged losses at each checkpoint (estimates on random batches, not the final fixed-slice score)."], None, ["01_default_run.png", "02_full_runs.png", "08_schedule.png"]),
    ("Every full-budget setting", ["One seed each."], None, ["04_all_settings.png"]),
    ("Claims checked", ["Arithmetic recomputed; model rebuilt from the notebook cells on a CPU."], CLAIMS, []),
    ("Window length", ["Same trained models, scored with equal windows."], None, ["05_window_effect.png"]),
    ("RoPE", ["Three seeds per group."], None, ["06_rope.png"]),
    ("Model size", ["Same compute budget, so larger models train on fewer characters."], SIZE, ["07_model_size.png"]),
    ("Limitations", LIMITS, None, []),
])

d = style.Deck()
d.title_slide(BY)
d.bullets("The task", ["Build a GPT from scratch: tokenizer, attention, blocks, training loop", "Pre-train on TinyStories, one character at a time",
                       "Improve it under a fixed compute budget of 2e14 FLOPs"],
          [(f"{F['T256 bs8']:.4f}", "final loss, nats per character"), (f"{C['compute']['T256 bs8']['params']:,}", "parameters")])
d.image("Model", ROOT / "submission/report/figures/fig_architecture.png")
d.table("Results", RESULTS)
for title, name in [("Against simple counting", "03_baselines"), ("Default run", "01_default_run"), ("Full-budget runs", "02_full_runs"),
                    ("Learning rate", "08_schedule"), ("Every setting", "04_all_settings"), ("The window-length effect", "05_window_effect"),
                    ("RoPE", "06_rope"), ("Model size", "07_model_size")]:
    d.image(title, ROOT / f"figures/{name}.png")
d.table("Claims checked", [[r[0], r[2]] for r in CLAIMS])
d.bullets("Limitations", LIMITS)
d.bullets("Takeaways", ["Check what a score rewards before trusting a gain", "Short runs can rank settings wrongly",
                        "With fixed compute, a bigger model is not automatically better"],
          [(f"{W['from_model']:+.4f}", "change at equal windows"), ("0.8142", "loss of the widest model")])
d.save(ROOT / "docs/A2_slides.pptx")
print("docs written")
