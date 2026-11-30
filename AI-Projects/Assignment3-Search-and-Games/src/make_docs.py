"""README, summary, scope, follow-up page, report and slides, filled from results/."""
import json
import subprocess

import submitted
import style

ROOT = submitted.ROOT
R = json.loads((ROOT / "results/followups.json").read_text())
TITLE = "Heuristic Search and Game-Tree Search"
BY = "Manidip Debnath, Oakland University. AI course, Assignment 3. Student coursework."
NB1 = "submission/notebook/A-star_Debnath.ipynb"
NB2 = "submission/notebook/Games_and_Monte_Carlo_Tree_Search_Debnath.ipynb"
REPORT = "submission/report/Assignment3_IEEE_Report_Debnath.pdf"
ORDER = ["provided", "most visited", "draw credit", "both changes"]
ROUTES = {r["algorithm"]: r for r in R["routes_all_pairs"]}
ABL, CACHE = R["work_ablation"], R["cache_errors"]
SAFE = [r["depth"] for r in R["depth_exhaustive"] if r["X"]["worst"] >= 0 and r["O"]["worst"] >= 0]


def mc(opponent, variant, n=1000):
    return next(r for r in R["mcts"] if (r["opponent"], r["variant"], r["simulations"]) == (opponent, variant, n))


def lost(opponent, variant, n=1000):
    r = mc(opponent, variant, n)
    return f"{r['losses']} of {r['games']} ({100 * r['losses'] / r['games']:.0f}%)"


VARIED, FIXED = "perfect, random among best", "perfect, fixed moves"
GAMES = mc(VARIED, "provided")["games"]

RESULTS = [["Measure (submitted work)", "Value"],
           ["Optimal route costs r1 to r4", "418, 910, 805, 445"],
           ["Cities expanded, A* against uniform-cost", "5/14/13/8 against 12/18/19/11"],
           ["Value of the empty tic-tac-toe board", "0 (a draw)"],
           ["Successor computations: minimax / alpha-beta", "549,945 / 23,177"],
           ["Games where the perfect player loses (188 as X, 733 as O)", "0"],
           ["MCTS as provided against random, 50 games (W/D/L)", "46/1/3"]]

a = ROUTES["A*"]
CLAIMS = [["Statement in the submission", "Check", "Verdict"],
          ["A* is optimal and expands less than uniform-cost on r1 to r4",
           f"All {a['pairs']} city pairs: optimal on {a['optimal']}, fewer expansions on {a['fewer_than_ucs']}, more on {a['more_than_ucs']}",
           "Holds beyond the four" if a["optimal"] == a["pairs"] and not a["more_than_ucs"] else "Partly"],
          ["Alpha-beta gives the minimax value with 4.2% of the work", "Re-run of the submitted code", "Reproduced"],
          ["Depth-limited alpha-beta needs 0.7% of the work",
           f"Cut-off alone {ABL['cutoff only']:,}, cache alone {ABL['cache only']:,}, both {ABL['both']:,}",
           "Reproduced; two effects combined"],
          ["From depth 5 the player never lost (100 games)", f"Every opponent reply: never loses at depths {SAFE[0]} to {SAFE[-1]}",
           "Holds, now exhaustive" if SAFE == [5, 6, 7, 8] else "See results"],
          ["Provided MCTS loses 14 of 20 games to a perfect player", f"Lost {lost(VARIED, 'provided')}",
           "Holds, at a lower rate"],
          ["Draw credit plus most visited gives the best result (16 draws of 16)",
           f"Varied perfect player: lost {lost(VARIED, 'both changes')} at 1,000 simulations, {lost(VARIED, 'both changes', 3000)} at 3,000",
           "Best of four; needs more than 1,000"],
          ["The drop from 300 to 1000 simulations is noise",
           f"Losses to random: {mc('random', 'provided', 300)['losses']} at 300, {mc('random', 'provided')['losses']} at 1000", "Holds"]]

VT = [["MCTS, 1000 simulations: games lost", "vs perfect, one fixed line", "vs perfect, varied", "vs random"]] + [
    [v] + [f"{mc(k, v)['losses']} of {GAMES}" for k in (FIXED, VARIED, "random")] for v in ORDER]
BT = [["Simulations per move", "As provided: lost to varied perfect", "Both changes: lost to varied perfect"]] + [
    [f"{n:,}"] + [lost(VARIED, v, n) for v in ("provided", "both changes")] for n in (100, 300, 1000, 3000)]
RT = [["380 city pairs", "Optimal", "Mean cost / optimal", "Worst", "Mean expanded"]] + [
    [r["algorithm"], str(r["optimal"]), f"{r['mean_ratio']:.3f}", f"{r['worst_ratio']:.2f}", f"{r['mean_expanded']:.1f}"]
    for r in R["routes_all_pairs"]]
AT = [["Alpha-beta from the empty board", "Successor computations"]] + [[k, f"{v:,}"] for k, v in ABL.items()]

CACHE_TEXT = (f"The provided cut-off search caches results by board only and ignores the alpha-beta window. Searching to full depth "
              f"from each of the {CACHE['positions']:,} non-terminal positions, it returns a wrong value on {CACHE['wrong_value']} "
              f"and a sub-optimal move on {CACHE['suboptimal_move']}. This is in the supplied scaffolding, not in the graded lines, "
              "and it did not make the depth 5 to 8 players lose a game from the start.")
MAIN = (f"The changed MCTS rules are a large improvement. At 1,000 simulations they still lost {lost(VARIED, 'both changes')} "
        f"games to a perfect player that varies its moves (the code as provided lost {lost(VARIED, 'provided')}). "
        f"At 3,000 simulations they lost {lost(VARIED, 'both changes', 3000)}, the provided rules {lost(VARIED, 'provided', 3000)}.")
LIMITS = ["The follow-up checks run the submitted functions, but each MCTS row is one seed set of "
          f"{GAMES} games, so differences of a few games mean little.",
          "The perfect opponents are built from exact values; a different tie rule changes the MCTS loss counts.",
          "Everything about routes is one 20-city map, and everything about games is 3 by 3 tic-tac-toe.",
          "The browser demo is a JavaScript copy of the algorithms, not the submitted Python."]


def md(rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [rows[0], ["---"] * len(rows[0])] + rows[1:])


def img(name, alt):
    return f"![{alt}](figures/anim/{name}.gif)"


bullets = "\n".join(f"- {x}" for x in LIMITS)

(ROOT / "README.md").write_text(f"""<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# {TITLE}

{BY}

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

A* route finding on a 20-city map, then minimax, alpha-beta and Monte Carlo tree search playing tic-tac-toe. The submission is kept unchanged; the extension runs its code, tests its claims and adds a playground.

![Assignment 3 at a glance](assets/glance.svg)

{img('astar_race', 'Uniform-cost search and A* expanding cities from E to T')}

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A3_extensions.ipynb) | [Slides](docs/A3_slides.pdf) | [Report](docs/A3_extension_report.pdf) | [A* notebook]({NB1}) | [Games notebook]({NB2}) | [Submitted report]({REPORT})

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Two notebooks, report and outputs in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, many more games, animations, playground, report, slides and tests |

AI assistance (Claude) was used to build the extension.

## Results
{md(RESULTS)}

## Checking the claims
{md(CLAIMS)}

## Route finding
{img('weight_sweep', 'Raising the weight on the heuristic')}

{img('all_pairs', 'Six strategies over all city pairs')}

{md(RT)}

## Game search
{img('depth', 'Which depth cut-offs can lose')}

{md(AT)}

{CACHE_TEXT}

## Monte Carlo tree search
{img('mcts_visits', 'Simulations spreading over the moves')}

{img('mcts_variants', 'Four versions of the final rules')}

{md(VT)}

{img('mcts_budget', 'Losses to a random player by simulation budget')}

{md(BT)}

## Playground
{img('demo', 'The playground in use: route search, then a game of tic-tac-toe')}

*A recording of the browser playground, a JavaScript copy of the algorithms.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser: run the searches on the map, and play tic-tac-toe against the provided MCTS, the changed one or a perfect player.

## Limitations
{bullets}

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py      # about 40 minutes on two cores
python src/make_figures.py
python src/make_demo.py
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

**Main follow-up finding.** {MAIN}

{md(CLAIMS)}

## Limitations
{bullets}
""")
(ROOT / "docs/FOLLOWUPS.md").write_text(f"""# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/followups.py`](../src/followups.py). Numbers: [`../results/followups.json`](../results/followups.json).

## Does the A* result hold beyond four routes?
{md(RT)}

## Where does the saving in the cut-off search come from?
{md(AT)}

## A weakness in the supplied cache
{CACHE_TEXT}

## MCTS with many more games
{md(VT)}

{md(BT)}

{MAIN}

A perfect player that always answers the same way tests only one line of play, so the table shows both kinds.
""")
(ROOT / "docs/SCOPE.md").write_text("""# Scope

**In scope:** running the submitted functions, exhaustive checks, repeated games, charts, playground and documents.

**Out of scope:** changing the submitted files or the graded lines, other maps or games.

**Before making this public:** the submitted notebooks contain the course's assignment text and solutions and the author's email. Check the course rules.
""")
(ROOT / "submission/README.md").write_text("""# Submitted files

Kept as handed in.

| Folder | Contents |
|---|---|
| `notebook/` | Part 1 (A*) and Part 2 (minimax and MCTS) |
| `report/` | IEEE-style report |
| `outputs/` | Zip of exported figures, tables, text and code, and the report figures |
""")

deck = style.Deck()
deck.title_slide("Follow-up testing of Assignment 3. Built with AI assistance (Claude).")
deck.table("Submitted results", RESULTS)
deck.table("The claims, tested", CLAIMS)
deck.chart("All 380 city pairs", "02_all_pairs.png") if (ROOT / "figures/slides/02_all_pairs.png").exists() else \
    deck.image("All 380 city pairs", ROOT / "figures/02_all_pairs.png")
deck.table("What makes the cut-off search cheap", AT, "The supplied search both cuts off at depth 6 and caches boards.")
deck.image("Depth cut-off against every opponent reply", ROOT / "figures/06_depth.png")
deck.table("MCTS: games lost", VT)
deck.image("MCTS: four versions of the rules", ROOT / "figures/04_mcts_variants.png")
deck.table("More simulations", BT, MAIN)
deck.bullets("Limitations", LIMITS)
deck.save(ROOT / "docs/A3_slides.pptx")
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(ROOT / "docs"),
                str(ROOT / "docs/A3_slides.pptx")], check=True, capture_output=True)

style.report(ROOT / "docs/A3_extension_report.pdf", f"{TITLE}: follow-up report", BY + " Built with AI assistance (Claude).", [
    ("What was checked", ["The submitted functions are loaded straight from the notebooks and run.", MAIN], CLAIMS, []),
    ("Route finding", [f"A* was optimal on {a['optimal']} of {a['pairs']} city pairs."], RT, ["01_astar_race.png", "02_all_pairs.png"]),
    ("Game search", [CACHE_TEXT], AT, ["06_depth.png"]),
    ("Monte Carlo tree search", [MAIN], VT, ["04_mcts_variants.png", "05_mcts_budget.png"]),
    ("Limitations", LIMITS, None, [])])
print("documents written")
