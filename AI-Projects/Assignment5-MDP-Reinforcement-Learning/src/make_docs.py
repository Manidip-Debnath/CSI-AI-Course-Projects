"""README, summary, scope, follow-up page, report and slides, filled from results/."""
import json
import subprocess

import numpy as np

import submitted
import style
from style import md_table as md

ROOT = submitted.ROOT
R = json.loads((ROOT / "results/followups.json").read_text())
TITLE = "Planning and Learning on a Slippery Ledge"
BY = "Manidip Debnath, Oakland University. AI course, Assignment 5. Student coursework."
NB = "submission/notebook/Manidip_Debnath_mdps_and_rl.ipynb"
PAPER = "submission/report/Manidip_Debnath_Assignment5_Paper.pdf"
C, E, A, X, N = R["coupling"], R["exploration"], R["sarsa"], R["crossovers"], R["never_explores"]
SEP, SHARED = R["step_sizes"], C["td_shared"]
pct = lambda v: f"{100 * v:.1f}%"

RESULTS = [["Measure (submitted work)", "Value"],
           ["Value at S: random policy / safe route / best", "-0.5950 / 0.5416 / 0.5452"],
           ["Value iteration sweeps (slip 0.1 / slip 0)", "22 / 6"],
           ["Best first move turns from right to up at slip", "0.05"],
           ["Monte Carlo estimate of the random policy, 5000 episodes", "-0.5927 (exact -0.5950)"],
           ["TD(0) RMS error after 3000 episodes, step 0.01 / 0.05 / 0.2", "0.043 / 0.076 / 0.119"],
           ["Value of the Q-learning policy at S", "0.5416"],
           ["Training return, Q-learning / SARSA (6 seeds)", "0.4535 / 0.4411"]]

CLAIMS = [["Statement in the submission", "Check", "Verdict"],
          ["TD(0) error after 3000 episodes: 0.043 / 0.076 / 0.119",
           "These runs share one seed between environment and agent, which changes the world. Separate seeds, 100 runs: "
           + " / ".join(f"{SEP[a]['mean'][2]:.3f}" for a in ("0.01", "0.05", "0.2")),
           "Numbers affected; ranking holds"],
          ["A decaying step size such as 1/N(s) is the usual remedy",
           f"After 3000 episodes: 1/N(s) {SEP['1/N(s)']['mean'][2]:.3f}, 10/(10+N(s)) {SEP['10/(10+N(s))']['mean'][2]:.3f}, "
           f"constant 0.01 {SEP['0.01']['mean'][2]:.3f}", "Depends on the schedule"],
          ["The best move at S becomes up at slip 0.05", f"Exact switch at {X['slip_up_beats_right_at_S']:.4f}",
           "Holds on the 0.01 grid used"],
          ["With epsilon 0 the robot learns nothing",
           f"No run of 40 found a useful policy; the chance of any reward in a 5000-episode run is {pct(N['in_5000_episodes'])}",
           "Holds almost always"],
          ["The learned greedy policy is as good as value iteration's",
           f"Scores 0.5416 or more in {pct(E['0.1']['reach_best_route'])} of 200 runs (epsilon 0.1) and "
           f"{pct(E['0.3']['reach_best_route'])} (epsilon 0.3)", "Usually"],
          ["The two mistakes are in the rarely visited cells (1,2) and (1,3)",
           f"Differ from value iteration in {pct(E['0.1']['differ_by_cell'][7])} and {pct(E['0.1']['differ_by_cell'][8])} of 200 runs",
           "Holds"],
          ["No reliable difference between Q-learning and SARSA with 6 seeds",
           f"200 seeds: Q-learning ahead by {A['mean_gap']:.4f} (95% interval {A['ci95'][0]:.4f} to {A['ci95'][1]:.4f})",
           "Small difference appears"],
          ["Monte Carlo agrees with the exact value",
           f"40 runs: {np.mean(C['mc_separate']):.4f} with separate seeds, {np.mean(C['mc_shared']):.4f} with a shared seed", "Holds"]]

SS = [["TD(0) step size", "RMS error, 30 episodes", "300", "3000", "Estimate of V(S), episodes 1500 to 3000"]] + [
    [a] + [f"{v:.3f}" for v in SEP[a]["mean"]] + [f"{SEP[a]['late_V_S']:.3f}"] for a in SEP]
CT = [["Random policy, same step size 0.01", "Same seed", "Separate seeds"],
      ["Slip rate when intending up / right / down / left",
       " / ".join(f"{100 * v:.0f}%" for v in C["slip_rate_shared"]),
       " / ".join(f"{100 * v:.0f}%" for v in C["slip_rate_separate"])],
      ["TD estimate of V(S), episodes 1500 to 3000, 100 runs", f"{SHARED['0.01']['late_V_S']:.3f}", f"{SEP['0.01']['late_V_S']:.3f}"],
      ["Exact value of the world being simulated", f"{C['coupled_world_value']:.3f}", f"{C['true_value']:.3f}"]]
ET = [["Epsilon", "Runs", "Policy scores 0.5416+", "Worst policy value", "Training return"]] + [
    [e, str(r["runs"]), pct(r["reach_best_route"]), f"{r['worst_value']:.3f}", f"{r['mean_late_return']:.3f}"] for e, r in E.items()]

SEED_TEXT = (
    "In the TD(0) cells the environment and the agent are created with the same seed, so they draw the same stream of random "
    "numbers. One number then picks the action and also decides whether the move slips. Because 'left' is chosen when that "
    f"number is high, and slips happen when it is high, only 'left' ever slips ({100 * C['slip_rate_shared'][3]:.0f}% of the "
    "time); the other three moves never do. TD(0) then learns the value of this other world "
    f"({C['coupled_world_value']:.3f}) and not the specified one ({C['true_value']:.3f}). The seeding is in cells marked "
    "'Do not modify' and in the TODO 8 test. The submitted TD functions themselves are correct.")
STEP_TEXT = ("With separate seeds the ranking of the three constant step sizes stays the same. 1/N(s) is still biased after "
             "3000 episodes because its early, wrong targets fade slowly; 10/(10+N(s)) does as well as 0.01.")
CROSS_TEXT = (f"At slip 0.1 and discount 0.9, moving up beats moving right at S from slip {X['slip_up_beats_right_at_S']:.4f}. "
              f"Cells (1,2) and (1,3) switch to up at discounts {X['gamma_up_beats_right_at_12']:.4f} and "
              f"{X['gamma_up_beats_right_at_13']:.4f}.")
SARSA_TEXT = (f"Mean training return over the last 500 of 3000 episodes: Q-learning {A['late']['Q-learning']:.4f}, SARSA "
              f"{A['late']['SARSA']:.4f}. Greedy policy value at S: {A['value']['Q-learning']:.4f} and {A['value']['SARSA']:.4f}. "
              "The gap is real over 200 seeds but small, and applies to this world, step size and epsilon only.")
EPS_TEXT = (f"With epsilon 0 a reward needs a chain of sideways slips: {N['per_episode']:.1e} per episode. Too much exploring "
            "also hurts what is learned in 5000 episodes.")
OTHER_TEXT = ("The paper's appendix shows NumPy 2.5.3 while the submitted notebook and program output show 2.2.6. The paper "
              "refers to a supplementary/ folder, but the files are in outputs/. The separate re-implementation it mentions is "
              "not among the files, so it was not re-run.")
LIMITS = ["One small made-up world (15 cells). Nothing here shows how these methods behave on larger problems.",
          "Follow-ups use step size 0.1 for Q-learning and SARSA, as submitted; other values were not tried.",
          "The Q-learning and SARSA cells also use equal seeds. Their random draws drift apart after the first exploring "
          "steps, and the follow-ups with separate seeds give similar results.",
          "The browser playground is a JavaScript copy of the rules, not the submitted Python."]

bullets = "\n".join(f"- {x}" for x in LIMITS)
img = lambda name, alt: f"![{alt}](figures/anim/{name}.gif)"

(ROOT / "README.md").write_text(f"""<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# {TITLE}

{BY}

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A robot on a slippery ledge, solved twice: with the model known (policy evaluation, value iteration) and from experience (Monte Carlo, TD(0), Q-learning). The submission is kept unchanged; the extension runs its code, tests its claims further and adds a playground.

![Assignment 5 at a glance](assets/glance.svg)

{img('robot_walk', 'The robot following the best policy in real episodes')}

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A5_extensions.ipynb) | [Slides](docs/A5_slides.pdf) | [Report](docs/A5_extension_report.pdf) | [Submitted notebook]({NB}) | [Submitted paper]({PAPER})

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, paper and outputs in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, follow-up experiments, animations, playground, report, slides and tests |

AI assistance (Claude) was used to build the extension.

## Results
{md(RESULTS)}

## Checking the claims
{md(CLAIMS)}

## Main finding: a shared seed changes the world
{img('seed_coupling', 'Slip rate of each move with shared and separate seeds')}

{img('td_bias', 'TD estimate with shared and separate seeds')}

{SEED_TEXT}

{md(CT)}

## Planning
{img('value_iteration', 'Value iteration sweep by sweep')}

{img('slip_sweep', 'Best policy as the slip probability grows')}

{CROSS_TEXT}

## Step sizes
{img('step_sizes', 'TD error for five step size rules')}

{md(SS)}

{STEP_TEXT}

## Exploration
{img('q_learning', 'Greedy policy while Q-learning trains')}

{img('exploration', 'Effect of epsilon over many seeds')}

{md(ET)}

{EPS_TEXT}

## Q-learning and SARSA
{img('sarsa_gap', 'Difference in training return over 200 seeds')}

{SARSA_TEXT}

## Notes on the files
{OTHER_TEXT}

## Playground
{img('demo', 'The playground in use')}

*A recording of the browser playground.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser to try it yourself.

## Limitations
{bullets}

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py      # about 10 minutes on 2 cores
python src/make_figures.py
python src/record_demo.py    # needs playwright
python src/make_docs.py      # slides to PDF needs LibreOffice
python src/make_notebook.py  # needs jupyter
```

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original assignment files |
| `src/` | Loader for the submitted code, checks and generators |
| `results/` | Numbers from the follow-up runs |
| `figures/`, `assets/` | Charts, animations and banner |
| `docs/` | Playground, summary, follow-ups, report, slides and scope |
| `notebooks/` | Executed extension notebook |
| `tests/` | Tests |
""")

(ROOT / "docs/SUMMARY.md").write_text(f"""# {TITLE}: one-page summary

{BY}

{md(RESULTS)}

**Main follow-up finding.** {SEED_TEXT}

{md(CLAIMS)}

## Limitations
{bullets}
""")
(ROOT / "docs/FOLLOWUPS.md").write_text(f"""# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/followups.py`](../src/followups.py). Numbers: [`../results/followups.json`](../results/followups.json).

## Shared seed
{SEED_TEXT}

{md(CT)}

## Step sizes (separate seeds, 100 runs each)
{md(SS)}

{STEP_TEXT}

## Where the best policy changes
{CROSS_TEXT}

## Exploration
{md(ET)}

{EPS_TEXT}

## Q-learning and SARSA
{SARSA_TEXT}

## Notes on the files
{OTHER_TEXT}
""")
(ROOT / "docs/SCOPE.md").write_text("""# Scope

**In scope:** running the submitted functions, repeated runs over seeds, sensitivity checks, charts, playground and documents.

**Out of scope:** changing the submitted files or the course's environment code.

**Before making this public:** the submitted notebook contains the course's assignment text and solutions, the notebook and paper contain the author's name or email, and the extension describes a seeding problem in course-provided cells. Check the course rules.
""")
(ROOT / "submission/README.md").write_text("""# Submitted files

Kept as handed in.

| Folder | Contents |
|---|---|
| `notebook/` | The assignment notebook with outputs |
| `report/` | IEEE-style paper |
| `outputs/` | Program output, notebook as HTML, figures and the original file list |
""")

deck = style.Deck()
deck.title_slide("Follow-up testing of Assignment 5. Built with AI assistance (Claude).")
deck.table("Submitted results", RESULTS)
deck.table("The claims, tested", CLAIMS)
deck.image("A shared seed: only one move slips", ROOT / "figures/04_seed_coupling.png")
deck.image("TD converges to the other world's value", ROOT / "figures/05_td_bias.png")
deck.table("The shared seed, in numbers", CT, "The seeding is in course-provided cells; the submitted TD functions are correct.")
deck.image("Where the route flips", ROOT / "figures/03_slip.png")
deck.image("Step sizes, 100 seeds each", ROOT / "figures/06_step_sizes.png")
deck.image("How much to explore", ROOT / "figures/07_exploration.png")
deck.image("Q-learning and SARSA, 200 seeds", ROOT / "figures/08_sarsa.png")
deck.bullets("Limitations", LIMITS)
deck.save(ROOT / "docs/A5_slides.pptx")
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(ROOT / "docs"),
                str(ROOT / "docs/A5_slides.pptx")], check=True, capture_output=True)

style.report(ROOT / "docs/A5_extension_report.pdf", f"{TITLE}: follow-up report", BY + " Built with AI assistance (Claude).", [
    ("What was checked", ["The submitted functions are loaded straight from the notebook and run."], CLAIMS, []),
    ("A shared seed changes the world", [SEED_TEXT], CT, ["04_seed_coupling.png", "05_td_bias.png"]),
    ("Step sizes", [STEP_TEXT], SS, ["06_step_sizes.png"]),
    ("Where the best policy changes", [CROSS_TEXT], None, ["03_slip.png"]),
    ("Exploration", [EPS_TEXT], ET, ["07_exploration.png"]),
    ("Q-learning and SARSA", [SARSA_TEXT], None, ["08_sarsa.png"]),
    ("Limitations and notes", LIMITS + [OTHER_TEXT], None, [])])
print("documents written")
