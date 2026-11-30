"""README, summary, scope, follow-up page, report and slides, filled from results/."""
import json
import subprocess

import submitted
import style
from style import md_table as md

ROOT = submitted.ROOT
R = json.loads((ROOT / "results/followups.json").read_text())
TITLE = "Four Core Skills of AI: Search, Learning, Uncertainty and Reward"
BY = "Manidip Debnath, Oakland University. AI course, Assignment 7. Student coursework."
NB = "submission/notebook/four_core_skills_completed.ipynb"
PAPER = "submission/report/Manidip_Debnath_IEEE_Report.pdf"
pct = lambda v, d=0: f"{100 * v:.{d}f}%"

T, P, K, V, SL = R["ties"], R["polynomials"], R["knn"], R["sensor"], R["slope"]
AB = {r["n"]: r for r in R["alphabeta"]}
M = {(r["n"], r["iterations"]): r for key in ("larger_budget", "budget", "sizes") for r in R["mcts"][key]}
NOB = {r["n"]: r["correct"] for r in R["mcts"]["no_bonus"]}
WITHB = {r["n"]: r["correct"] for r in R["mcts"]["with_bonus"]}
Q = {r["epsilon"]: r for r in R["q"]["500"]}
QL = {(r["epsilon"], r["episodes"]): r for r in R["q"]["longer"]}
PG = {r["setting"]: r for r in R["policy"]}
PG8 = PG["group of 8, group mean"]

RESULTS = [["Measure (submitted work)", "Value"],
           ["Submitted tests passing", "13 of 13"],
           ["Places expanded in the town: A* / uniform-cost search", "5 / 8"],
           ["Positions alpha-beta visits from 20 matches", "5,407 of 28,656"],
           ["Test error of polynomials of degree 1 / 3 / 9", "2.94 / 4.81 / 48.95"],
           ["kNN test accuracy for k = 1 / 5 / 15 / 40", "0.775 / 0.925 / 0.950 / 0.425"],
           ["Value of the rain sensor / of a perfect forecast", "0.36 / 0.80"],
           ["Q-learning, epsilon 0.3: mean return, last 100 episodes", "0.723"],
           ["Policy gradient: P(route B) after 100 updates", "0.972"]]

CLAIMS = [["Statement in the submission", "Check", "Verdict"],
          ["All 13 tests pass and the notebook prints its SUMMARY line", "Re-run: 13 pass, SUMMARY line identical",
           "Reproduced"],
          ["On the depot floor the Manhattan heuristic expands 40 cells, about a quarter fewer than h = 0",
           f"5,000 random orders for ties: {T['Manhattan']['min']} to {T['Manhattan']['max']} cells, median "
           f"{T['Manhattan']['median']:.0f}; h = 0 needs {T['zero']['min']} to {T['zero']['max']}",
           "True for this tie order"],
          ["Alpha-beta visits about 19% of minimax's positions from 20 matches",
           f"Trying 'take 2' first: {AB[20]['take 2 first']:,} positions, "
           f"{pct(AB[20]['take 2 first'] / AB[20]['minimax'], 1)}", "Holds for this move order"],
          ["From 7 matches, tree search picks the winning move",
           f"7 matches: {pct(M[7, 300]['correct'])} of seeds. At 300 iterations, 13 matches: "
           f"{pct(M[13, 300]['correct'])}; 16 matches: {pct(M[16, 300]['correct'])}",
           "Holds at 7; larger games need more iterations"],
          ["Without the exploration bonus a good move can be dropped for good",
           f"Bonus removed, 7 matches: right in {pct(NOB[7])} of seeds, against {pct(WITHB[7])}", "Holds"],
          ["The straight line has the smallest test error",
           f"{pct(P['line_best'])} of {P['datasets']:,} new data sets; median test error {P['median'][0]:.1f} / "
           f"{P['median'][1]:.1f} / {P['median'][2]:,.0f}", "Holds"],
          ["k = 15 is best on the test deliveries",
           f"{K['datasets']:,} new data sets: mean accuracy {K['mean'][2]:.3f} against {K['mean'][1]:.3f} for k = 5; it beats "
           f"k = 5 in {pct(K['k15_beats_k5'])} and loses in {pct(K['k5_beats_k15'])}", "Holds on average, narrowly"],
          ["The sensor is worth most where a reading is most likely to change the decision (0.1)",
           f"Peak at 0.1 confirmed. Chance of changing the decision: {pct(V['change_probability']['0.099'])} just below, "
           f"{pct(V['change_probability']['0.101'])} just above", "Peak holds; the reason is imprecise"],
          ["Q-learning with epsilon 0.3 finds the best actions",
           f"{Q[0.3]['seeds']:,} seeds: {pct(Q[0.3]['optimal'])}. Epsilon 0.5: {pct(Q[0.5]['optimal'])}",
           "Usually, not always"],
          ["Epsilon 0.1 is not enough exploration in 500 episodes",
           f"{pct(Q[0.1]['optimal'], 1)} of seeds succeed; with 5,000 episodes {pct(QL[0.1, 5000]['optimal'])}", "Holds"],
          ["The policy gradient learns to prefer route B",
           f"100,000 runs: median P(B) {PG8['median']:.3f}, none below 0.5 after 100 updates", "Holds"]]

TT = [["Depot floor, ties broken at random", "Fewest cells", "Median", "Most"]] + [
    [name, str(r["min"]), f"{r['median']:.0f}", str(r["max"])] for name, r in
    (("Manhattan distance", T["Manhattan"]), ("h = 0", T["zero"]))]
ABT = [["Matches", "Minimax", "Alpha-beta, take 1 first", "Alpha-beta, take 2 first"]] + [
    [str(r["n"]), f"{r['minimax']:,}", f"{r['take 1 first']:,}", f"{r['take 2 first']:,}"] for r in R["alphabeta"]]
MT = [["Matches", "Iterations", "Seeds", "Winning move chosen"]] + [
    [str(n), f"{it:,}", str(M[n, it]["seeds"]), pct(M[n, it]["correct"])]
    for n, it in ((7, 300), (10, 300), (13, 300), (16, 300), (13, 1000), (16, 1000), (16, 3000))]
PT = [["Polynomial degree", "Median test error", "90th percentile"]] + [
    [d, f"{P['median'][i]:,.1f}", f"{P['p90'][i]:,.1f}"] for i, d in enumerate(("1", "3", "9"))]
ST = [["Deliveries to learn from", "Mean slope w", "Typical distance from 4"]] + [
    [f"{r['deliveries']:,}", f"{r['mean_w']:.3f}", f"{r['typical_error']:.3f}"] for r in SL["by_size"]]
QT = [["Epsilon (500 episodes)", "Seeds with optimal actions", "Mean return, last 100"]] + [
    [f"{r['epsilon']:g}", pct(r["optimal"], 1), f"{r['mean_return']:.3f}"] for r in R["q"]["500"]]
PGT = [["Setting, 100 updates", "Median P(B)", "5th percentile", "Above 0.95", "Groups with equal rewards"]] + [
    [k, f"{r['median']:.3f}", f"{r['p05']:.3f}", pct(r["above_095"]), pct(r["flat"], 1)] for k, r in PG.items()]

SEARCH_TEXT = (
    "Cost and optimality do not depend on how ties are broken, but the number of expanded cells does. The notebook's 40 is the "
    "largest count seen over 5,000 random tie orders. How much alpha-beta saves depends on which move it tries first.")
MCTS_TEXT = ("With 300 iterations the search is reliable up to about 11 matches and falls to a coin flip by 14. More iterations "
             "bring it back.")
DATA_TEXT = (
    f"In the notebook's draw all {P['n_inside']} test deliveries lie inside the training range, so the degree-9 error comes "
    f"from swings between the training points. Other draws are often far worse because the curve is also used beyond the "
    f"ends. The learning rate 0.05 is below the largest stable value of {SL['largest_stable_lr']:.3f} for these data.")
KNN_TEXT = ("The notebook says itself that k should be chosen on a validation set. Here k was compared on the test deliveries, so "
            "0.950 is an optimistic figure for the chosen k. Before the split each class has exactly 40 deliveries, "
            "so the majority class of the training half is the minority of the test half: k = 40 cannot reach 0.5 when the "
            "training half is unbalanced.")
VOI_TEXT = (f"The sensor is worth something only for priors between {V['useful_from']:.3f} and {V['useful_to']:.3f}. Outside "
            "that range neither reading changes the action.")
Q_TEXT = (f"The notebook's seed 0 succeeded with epsilon 0.3. More exploration succeeds more often but earns less while "
          f"learning. Starting every Q at 1 and acting greedily, with no random actions at all (added), also ends with the best "
          f"action in every cell.")
PG_TEXT = ("On this two-route problem, removing the group baseline made no visible difference. A group of 2 learns nothing in "
           "more than half of its updates.")
LIMITS = ["Four tiny made-up problems. Nothing here shows how the methods behave on larger or real tasks.",
          "Repeated runs use the same made-up rules with new random numbers.",
          "Tie orders, move orders and the starting-value experiment were added; the notebook does not ask for them.",
          "The browser playground is a JavaScript copy of the rules, not the Python code.",
          "The report's 17 references were not checked."]

bullets = "\n".join(f"- {x}" for x in LIMITS)
img = lambda name, alt: f"![{alt}](figures/anim/{name}.gif)"

(ROOT / "README.md").write_text(f"""<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# {TITLE}

{BY}

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A delivery robot needs four skills: finding routes and moves, learning from data, deciding under uncertainty and learning from reward. The submission is kept unchanged; the extension runs its code, repeats its single runs many times and adds a playground.

![Assignment 7 at a glance](assets/glance.svg)

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A7_extensions.ipynb) | [Slides](docs/A7_slides.pdf) | [Report](docs/A7_extension_report.pdf) | [Submitted notebook]({NB}) | [Submitted report]({PAPER})

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, report with LaTeX source and printed outputs in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, follow-up experiments, animations, playground, report, slides and tests |

AI assistance (Claude) was used on this project, including the extension.

## Results
{md(RESULTS)}

## Checking the claims
{md(CLAIMS)}

## 1. Search
{img('astar_floor', 'A* and uniform-cost search expanding the depot floor')}

{SEARCH_TEXT}

{md(TT)}

{md(ABT)}

{img('mcts_sizes', 'How often tree search chooses the winning move')}

{MCTS_TEXT}

{md(MT)}

## 2. Learning from data
{img('overfitting', 'Polynomial fits to different draws of ten deliveries')}

{DATA_TEXT}

{md(PT)}

{md(ST)}

{img('knn', 'Decision regions of k-nearest neighbors as k grows')}

{KNN_TEXT}

## 3. Uncertainty
{img('voi', 'Value of the sensor as the prior changes')}

{VOI_TEXT}

## 4. Reward
{img('q_learning', 'Share of seeds with optimal actions against episodes')}

{Q_TEXT}

{md(QT)}

{img('policy', 'Probability of route B over updates')}

{PG_TEXT}

{md(PGT)}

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
python src/followups.py       # repeated runs, about 2 minutes on 2 cores
python src/make_figures.py
python src/record_demo.py     # needs playwright
python src/make_docs.py       # slides to PDF needs LibreOffice
python src/make_notebook.py   # needs jupyter
```

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original assignment files |
| `src/` | Loader for the submitted code, experiments and generators |
| `results/` | Numbers from the repeated runs |
| `figures/`, `assets/` | Charts, animations and banner |
| `docs/` | Playground, summary, follow-ups, report, slides and scope |
| `notebooks/` | Executed extension notebook |
| `tests/` | Tests |
""")

(ROOT / "docs/SUMMARY.md").write_text(f"""# {TITLE}: one-page summary

{BY}

{md(RESULTS)}

{md(CLAIMS)}

## Limitations
{bullets}
""")
(ROOT / "docs/FOLLOWUPS.md").write_text(f"""# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/`](../src/). Numbers: [`../results/`](../results/).

## Search
{SEARCH_TEXT}

{md(TT)}

{md(ABT)}

{MCTS_TEXT}

{md(MT)}

## Learning from data
{DATA_TEXT}

{md(PT)}

{md(ST)}

{KNN_TEXT}

## Uncertainty
{VOI_TEXT}

## Reward
{Q_TEXT}

{md(QT)}

{PG_TEXT}

{md(PGT)}
""")
(ROOT / "docs/SCOPE.md").write_text("""# Scope

**In scope:** running the submitted notebook code, repeating its runs over seeds and orders, charts, playground and documents.

**Out of scope:** changing the submitted files.

**Before making this public:** the submitted notebook contains the course's assignment text and solutions, and the files contain the author's email. Check the course rules.
""")
(ROOT / "submission/README.md").write_text("""# Submitted files

Kept as handed in. `original_README.txt` is the note that came with the package.

| Folder | Contents |
|---|---|
| `notebook/` | The assignment notebook with outputs |
| `report/` | IEEE-style report and its LaTeX source |
| `outputs/` | HTML copy of the executed notebook and its printed output |
""")

deck = style.Deck()
deck.title_slide("Follow-up testing of Assignment 7. Built with AI assistance (Claude).")
deck.table("Submitted results", RESULTS)
deck.table("The claims, tested (1)", CLAIMS[:7])
deck.table("The claims, tested (2)", CLAIMS[:1] + CLAIMS[7:])
deck.image("Search: what the heuristic saves", ROOT / "figures/01_astar.png")
deck.image("Tree search needs more iterations for larger games", ROOT / "figures/02_mcts.png")
deck.image("Overfitting: degree 9 swings between the points", ROOT / "figures/03_polynomials.png")
deck.image("k-nearest neighbors on the test deliveries", ROOT / "figures/04_knn.png")
deck.image("The sensor matters only for a range of priors", ROOT / "figures/05_voi.png")
deck.image("Q-learning: success depends on exploration", ROOT / "figures/06_q.png")
deck.image("Policy gradient over 5,000 seeds", ROOT / "figures/07_policy.png")
deck.bullets("Limitations", LIMITS)
deck.save(ROOT / "docs/A7_slides.pptx")
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(ROOT / "docs"),
                str(ROOT / "docs/A7_slides.pptx")], check=True, capture_output=True)

style.report(ROOT / "docs/A7_extension_report.pdf", f"{TITLE}: follow-up report", BY + " Built with AI assistance (Claude).", [
    ("What was checked", ["The submitted notebook's code is run as it is and its single runs are repeated."], CLAIMS, []),
    ("Search", [SEARCH_TEXT, MCTS_TEXT], MT, ["01_astar.png", "02_mcts.png"]),
    ("Learning from data", [DATA_TEXT, KNN_TEXT], PT, ["03_polynomials.png", "04_knn.png"]),
    ("Uncertainty", [VOI_TEXT], None, ["05_voi.png"]),
    ("Q-learning", [Q_TEXT], QT, ["06_q.png"]),
    ("Policy gradient", [PG_TEXT], PGT, ["07_policy.png"]),
    ("Limitations", LIMITS, None, [])])
print("documents written")
