"""README, summary, scope, follow-up page, report and slides, filled from results/."""
import json
import subprocess

import numpy as np

import submitted
import style
import summarise as Z
from style import md_table as md

ROOT = submitted.ROOT
R = json.loads((ROOT / "results/followups.json").read_text())
TITLE = "Policy Gradients: REINFORCE from a Bandit to CartPole"
BY = "Manidip Debnath, Oakland University. AI course, Assignment 6. Student coursework."
NB = "submission/notebook/policy_gradients_completed.ipynb"
PAPER = "submission/report/IEEE_report_From_Bandits_to_Balancing_Poles.pdf"
NAMES = {"total": "total return", "to-go": "reward-to-go", "baseline": "learned baseline",
         "batch-mean": "batch-mean baseline (added)", "discounted": "reward-to-go x gamma^t (added)"}
C = {v: Z.stats(v) for v in NAMES}
O = Z.five_seed_orderings()
T, G, B, M, D = (C[v] for v in NAMES)
SEEDS5 = {v: float(Z.of(v)[:5].mean()) for v in ("total", "to-go", "baseline")}
over107 = float(np.mean(Z.of("total") > 107))
W = {v: {k: float(np.median(Z.of(v, k))) for k in ("w_mean", "w_std", "w_rms")} for v in ("to-go", "batch-mean", "baseline")}
AT9 = R["baseline_table"][2]
L = {r["baseline"]: r for r in R["learners"]}
REC = R["recovery"]
A10 = R["step_sizes"][-1]
pct = lambda v: f"{100 * v:.1f}%"

RESULTS = [["Measure (submitted work)", "Value"],
           ["Variance of the one-pull estimate at the start, b = 0 / 0.5", "0.1225 / 0.0600"],
           ["Mean final pi(B): alpha 0.5 b 0 / alpha 0.5 b 0.5 / alpha 10", "0.896 / 0.956 / 0.566"],
           ["Alpha 10 runs ending on the worse arm", "43.4%"],
           ["CartPole, last 50 episodes, 5 seeds: total / to-go / baseline", "61.8 / 202.3 / 456.5"],
           ["Bias from dropping gamma^t (exact check, gamma 0.9)", "5 to 9%"],
           ["Scale of the group-mean gradient, K = 4", "3/4"]]

CLAIMS = [["Statement in the submission", "Check", "Verdict"],
          ["Ranking: learned baseline > reward-to-go > total return",
           f"50 seeds: {B['mean']:.0f} / {G['mean']:.0f} / {T['mean']:.0f}", "Holds"],
          ["With the total return no seed exceeds 107 steps",
           f"{pct(over107)} of 50 seeds exceed 107; the best reaches {T['max']:.0f}", "True for those 5 seeds only"],
          ["With the learned baseline every seed ends at 370 or more",
           f"{pct(B['at_least_400'])} of 50 reach 400; the worst ends at {B['min']:.0f}", "Usually, not always"],
          ["The baseline shrinks the weights mainly by removing their mean",
           f"Medians: rms {W['to-go']['w_rms']:.0f} to {W['baseline']['w_rms']:.0f}, std {W['to-go']['w_std']:.0f} to "
           f"{W['baseline']['w_std']:.0f}. A batch average with no critic scores {M['mean']:.0f}", "Holds"],
          ["The bias from dropping gamma^t is small compared with the variance it avoids",
           f"On CartPole: with gamma^t {D['mean']:.0f} (se {D['se']:.0f}, {D['n']} seeds), without {G['mean']:.0f} "
           f"(se {G['se']:.0f})", "No clear difference seen"],
          ["The best constant baseline is the policy's own expected reward",
           f"Only while both arms are equally likely. At pi(B) = 0.9 it is {AT9['best_b']:.2f}, while J = {AT9['J']:.2f}",
           "Holds at the start only"],
          ["Only 0.5% of runs on the worse arm after 20 pulls ever recover",
           f"{pct(REC['recovered_by_200'])} by pull 200, {pct(REC['recovered_by_2000'])} by pull 2000",
           "'Ever' is too strong"],
          ["With alpha 10, 43.4% of runs end on the worse arm",
           f"100,000 runs: {pct(A10['b0_wrong'])}", "Holds; 40% is the better estimate"],
          ["The group mean scales the gradient by (K-1)/K",
           f"All 256 groups enumerated: {R['group']['0.5']['group mean']:.2f} at pi(B) 0.5 and "
           f"{R['group']['0.9']['group mean']:.2f} at 0.9", "Holds"],
          ["104,503 test cases, exact-gradient check and 20 injected bugs",
           "Both scripts re-run: same counts, 1 flagged case, all 20 bugs caught", "Reproduced"]]

CT = [["CartPole, mean length over the last 50 episodes", "Seeds", "Mean", "Standard error", "Median", "Worst", "Best",
       "400 or more"]] + [[NAMES[v], str(c["n"]), f"{c['mean']:.0f}", f"{c['se']:.0f}", f"{c['median']:.0f}", f"{c['min']:.0f}",
                           f"{c['max']:.0f}", pct(c["at_least_400"])] for v, c in C.items()]
WT = [["Weights, median over runs (last 10 updates)", "Mean", "Standard deviation", "Root mean square"]] + [
    [NAMES[v], f"{w['w_mean']:.1f}", f"{w['w_std']:.1f}", f"{w['w_rms']:.1f}"] for v, w in W.items()]
BT = [["pi(B)", "Expected reward J", "Best b", "Variance, b = 0", "Variance, b = J", "Variance, best b"]] + [
    [f"{r['pi_B']:g}", f"{r['J']:.3f}", f"{r['best_b']:.3f}", f"{r['var_0']:.4f}", f"{r['var_J']:.4f}", f"{r['var_best']:.4f}"]
    for r in R["baseline_table"]]
LT = [["alpha 0.5, 100,000 runs", "Mean pi(B), 100 pulls", "200", "1000", "Worse arm preferred, 200 pulls"]] + [
    [k, f"{r['mean_100']:.3f}", f"{r['mean_200']:.3f}", f"{r['mean_1000']:.3f}", pct(r["wrong_200"])] for k, r in L.items()]
AT = [["Step size", "b = 0: worse arm", "b = 0.5: worse arm"]] + [
    [f"{r['alpha']:g}", pct(r["b0_wrong"]), pct(r["b05_wrong"])] for r in R["step_sizes"]]

SEED_TEXT = (
    f"The ranking holds with 50 seeds per method. The levels move a lot with five seeds: 95% of random choices of five give a "
    f"mean between {O['range']['total'][0]:.0f} and {O['range']['total'][1]:.0f} (total return), "
    f"{O['range']['to-go'][0]:.0f} and {O['range']['to-go'][1]:.0f} (reward-to-go) and {O['range']['baseline'][0]:.0f} and "
    f"{O['range']['baseline'][1]:.0f} (learned baseline). The same ordering of means appears in {pct(O['mean'])} of such "
    f"choices, and the same ordering of worst seeds in {pct(O['worst'])}.")
MACHINE_TEXT = (f"Seeds 0 to 4 on this third environment (PyTorch {Z.CART['torch'].split('+')[0]}) give "
                f"{SEEDS5['total']:.1f} / {SEEDS5['to-go']:.1f} / {SEEDS5['baseline']:.1f}. The submitted run gave "
                "61.8 / 202.3 / 456.5 and the report's re-run 61.8 / 198.7 / 484.0.")
BASE_TEXT = ("The best constant baseline for two arms weights each arm's pay rate by the OTHER arm's probability. It equals the "
             "expected reward only at 50/50. The report's derivation for the starting point is correct; its conclusion states it "
             "generally. In practice it made no visible difference here: b = J, the best b and b = 0.5 learn equally fast, "
             "and all three are far better than b = 0.")
STEP_TEXT = "A baseline makes large steps much less likely to lock onto the worse arm, but does not remove the problem."
EXTRA_TEXT = ("'Batch-mean' subtracts the mean reward-to-go of the 5 episodes in an update and uses no second network. "
              "'Discounted' multiplies the reward-to-go by gamma^t. Both use the submitted functions inside the same loop.")
NOTES_TEXT = ("The notes that came with the submitted package are kept in submission/original_README.md. They say the report's "
              "12 references were typed from memory; they were not checked here.")
LIMITS = ["Two small problems. Nothing here shows how the methods behave on larger tasks, and no language model was trained.",
          "One step size, network size and episode count for CartPole, as submitted.",
          "CartPole numbers depend on the machine and build; expect different values, not necessarily a different ranking.",
          "The five-seed percentages are resampled from the 50 seeds that were run.",
          "The browser playground is a JavaScript copy of the physics and update rules, with one trained network per method."]

bullets = "\n".join(f"- {x}" for x in LIMITS)
img = lambda name, alt: f"![{alt}](figures/anim/{name}.gif)"

(ROOT / "README.md").write_text(f"""<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# {TITLE}

{BY}

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A policy learned directly by gradient ascent: first on a two-armed bandit where the exact answer is known, then on CartPole with three ways of weighting the actions. The submission is kept unchanged; the extension runs its code, tests its claims further and adds a playground.

![Assignment 6 at a glance](assets/glance.svg)

{img('balance', 'Three trained policies balancing the pole')}

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A6_extensions.ipynb) | [Slides](docs/A6_slides.pdf) | [Report](docs/A6_extension_report.pdf) | [Submitted notebook]({NB}) | [Submitted report]({PAPER})

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, report, outputs and verification scripts in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, follow-up experiments, animations, playground, report, slides and tests |

AI assistance (Claude) was used on this project, including the extension.

## Results
{md(RESULTS)}

## Checking the claims
{md(CLAIMS)}

## CartPole over 50 seeds
{img('cartpole_curves', 'Training curves, median and middle half')}

{img('cartpole_seeds', 'Final result of every seed')}

{md(CT)}

{SEED_TEXT}

{MACHINE_TEXT}

{EXTRA_TEXT}

## What the baseline removes
{img('weights', 'Mean, standard deviation and root mean square of the weights')}

{md(WT)}

## Which baseline gives the least noise?
{img('best_baseline', 'Variance against baseline as the policy changes')}

{md(BT)}

{BASE_TEXT}

{md(LT)}

## Step size
{img('bandit_learners', 'Three bandit learners')}

{img('alpha_sweep', 'Share of runs preferring the worse arm against step size')}

{md(AT)}

{STEP_TEXT}

## Playground
{img('demo', 'The playground in use')}

*A recording of the browser playground.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser to try it yourself.

## Limitations
{bullets}

## Notes on the files
{NOTES_TEXT}

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py       # bandit, about a minute
python src/cartpole_runs.py   # 230 training runs, about 25 minutes on 2 cores
python src/make_figures.py
python src/build_demo.py
python src/record_demo.py     # needs playwright
python src/make_docs.py       # slides to PDF needs LibreOffice
python src/make_notebook.py   # needs jupyter
```

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original assignment files |
| `src/` | Loader for the submitted code, experiments and generators |
| `results/` | Numbers from the follow-up runs and the three saved policies |
| `figures/`, `assets/` | Charts, animations and banner |
| `docs/` | Playground, summary, follow-ups, report, slides and scope |
| `notebooks/` | Executed extension notebook |
| `tests/` | Tests |
""")

(ROOT / "docs/SUMMARY.md").write_text(f"""# {TITLE}: one-page summary

{BY}

{md(RESULTS)}

**Main follow-up findings.** {SEED_TEXT} {BASE_TEXT}

{md(CLAIMS)}

## Limitations
{bullets}
""")
(ROOT / "docs/FOLLOWUPS.md").write_text(f"""# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/`](../src/). Numbers: [`../results/`](../results/).

## CartPole over 50 seeds
{md(CT)}

{SEED_TEXT}

{MACHINE_TEXT}

{EXTRA_TEXT}

## The weights
{md(WT)}

## The best constant baseline
{md(BT)}

{BASE_TEXT}

{md(LT)}

## Step size
{md(AT)}

{STEP_TEXT}

## Notes on the files
{NOTES_TEXT}
""")
(ROOT / "docs/SCOPE.md").write_text("""# Scope

**In scope:** running the submitted functions, repeated runs over seeds, sensitivity checks, charts, playground and documents.

**Out of scope:** changing the submitted files or the course's environment code.

**Before making this public:** the submitted notebook contains the course's assignment text and solutions, the report and package notes contain the author's email, and the package notes mention AI assistance and course rules. Check the course rules.
""")
(ROOT / "submission/README.md").write_text("""# Submitted files

Kept as handed in. `original_README.md` is the note that came with the package.

| Folder | Contents |
|---|---|
| `notebook/` | The assignment notebook with outputs, and an HTML copy |
| `report/` | IEEE-style report and its LaTeX source |
| `output/` | Printed outputs, plots and verification scripts |
""")

deck = style.Deck()
deck.title_slide("Follow-up testing of Assignment 6. Built with AI assistance (Claude).")
deck.table("Submitted results", RESULTS)
deck.table("The claims, tested (1)", CLAIMS[:6])
deck.table("The claims, tested (2)", CLAIMS[:1] + CLAIMS[6:])
deck.image("CartPole: 50 seeds per method", ROOT / "figures/05_curves.png")
deck.image("Every seed, five ways of weighting", ROOT / "figures/06_seeds.png")
deck.image("The baseline removes the mean of the weights", ROOT / "figures/07_weights.png")
deck.image("The best baseline is not J once the policy leans", ROOT / "figures/02_best_baseline.png")
deck.image("Large steps lock onto the worse arm", ROOT / "figures/04_alpha.png")
deck.bullets("Limitations", LIMITS)
deck.save(ROOT / "docs/A6_slides.pptx")
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(ROOT / "docs"),
                str(ROOT / "docs/A6_slides.pptx")], check=True, capture_output=True)

small = lambda rows, cols: [[r[i] for i in cols] for r in rows]
style.report(ROOT / "docs/A6_extension_report.pdf", f"{TITLE}: follow-up report", BY + " Built with AI assistance (Claude).", [
    ("What was checked", ["The submitted functions are loaded straight from the notebook and run."], CLAIMS, []),
    ("CartPole over 50 seeds", [SEED_TEXT, MACHINE_TEXT, EXTRA_TEXT], small(CT, [0, 2, 3, 5, 6, 7]),
     ["05_curves.png", "06_seeds.png"]),
    ("What the baseline removes", ["Reward-to-go weights have a large positive mean; both baselines remove it."], WT,
     ["07_weights.png"]),
    ("The best constant baseline", [BASE_TEXT], BT, ["02_best_baseline.png"]),
    ("Step size", [STEP_TEXT], AT, ["04_alpha.png"]),
    ("Limitations and notes", LIMITS + [NOTES_TEXT], None, [])])
print("documents written")
