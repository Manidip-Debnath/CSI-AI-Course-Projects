"""README, summary, scope, follow-up page, report and slides, filled from results/."""
import json
import subprocess

import submitted
import style

ROOT = submitted.ROOT
R = json.loads((ROOT / "results/followups.json").read_text())
TITLE = "Deciding Under Uncertainty with Expected Utility"
BY = "Manidip Debnath, Oakland University. AI course, Assignment 4. Student coursework."
NB = "submission/notebook/Debnath_DUU_1_Notebook.ipynb"
REPORT = "submission/report/Debnath_DUU_2_Report.pdf"
D, F, E = R["fraud_seeds"], R["forecast"], R["edge_cases"]
PHONE, CAR = R["insurance"]
MIS = {r["scores"]: r for r in R["miscalibration"]}
LOW, MID, HIGH = D["gain_percentiles"]
BLOW, _, BHIGH = D["best_threshold_percentiles"]
TEN, THIRTY = R["prior_from_history"][:2]

RESULTS = [["Measure (submitted work)", "Value"],
           ["Expected profit of baking 100 / 200 / 300", "300 / 450 / 350 dollars"],
           ["Policy after a low / medium / high forecast", "bake 100 / 200 / 300"],
           ["Value of the forecast / better forecast / perfect information", "22 / 95.5 / 120 dollars per day"],
           ["Fraud threshold t*", "0.10"],
           ["Average utility at t* / at 0.5", "-4.170 / -7.208 dollars per transaction"],
           ["Most a ln-utility agent pays for phone / car insurance", "40.74 / 316.76 dollars"],
           ["Braking threshold; value of the camera", "0.0204; 2.34"]]

CLAIMS = [["Statement in the submission", "Check", "Verdict"],
          ["t* saves about 30,380 dollars per 10,000 transactions",
           f"{D['seeds']:,} samples: middle {MID:,.0f}, 95% between {LOW:,.0f} and {HIGH:,.0f}; expected {D['expected_gain']:,.0f}",
           "Right for that sample, low as an estimate"],
          ["The best threshold on data is close to t*",
           f"Best-on-data threshold ranges from {BLOW:.3f} to {BHIGH:.3f} (95%)", "Holds"],
          ["The rule is only as good as the calibration of the score",
           f"Scores too low: loss per transaction {-MIS['scores too low']['t_star']:.2f} against {-MIS['scores too low']['best']:.2f}",
           "Holds, now measured"],
          ["Information is never worth less than zero",
           f"Only if the forecast record is right: trusting a useless forecast loses {-F['useless_but_trusted']:.0f} dollars a day",
           "Holds with that condition"],
          ["A forecast has no value below about 0.57 accuracy and pays for itself from about 0.71",
           f"Starts at {F['voi_starts']:.4f}; worth 30 dollars from {F['worth_price']:.4f}", "Reproduced (0.705 rounds to 0.71)"],
          ["A risk-averse agent buys car insurance but not phone protection",
           f"True for ln up to {CAR['ln_buys_below_wealth']:,.0f} dollars of savings; a square-root agent pays only "
           f"{CAR['max_price']['square root']:.0f} for the car plan", "Depends on utility and wealth"],
          ["Camera value peaks at the threshold (6.85)", f"Exact peak {E['car_voi_peak']:.3f}", "Holds; rounds to 6.86"]]

MT = [["Expected loss per transaction, dollars", "Threshold 0.5", "t* on raw scores", "t* after recalibration"]] + [
    [r["scores"]] + [f"{-r[k]:.2f}" for k in ("half", "t_star", "recalibrated")] for r in R["miscalibration"]]
IT = [["Most worth paying, 10,000 savings"] + [f"{p['plan']} (price {p['price']})" for p in R["insurance"]]] + [
    [u] + [f"{p['max_price'][u]:.2f}" for p in R["insurance"]] for u in PHONE["max_price"]]
HT = [["Days of sales history", "Still picks bake 200", "Mean loss, dollars per day"]] + [
    [str(r["days"]), f"{100 * r['bakes_200']:.1f}%", f"{r['mean_loss']:.2f}"] for r in R["prior_from_history"]]

SEED_TEXT = (f"The submitted simulation is one sample. Its saving of {D['gain_seed0']:,.0f} dollars is below the middle of "
             f"{D['seeds']:,} samples ({MID:,.0f}); t* beat 0.5 in {D['t_star_better']:,} of them. Choosing the threshold that "
             f"looked best on one sample did slightly worse on average than using the formula "
             f"({D['utility_picked_mean']:.3f} against {D['utility_formula']:.3f} dollars per transaction).")
MIS_TEXT = ("With miscalibrated scores t* is no longer the right cut. When scores run too high or as the square root of the "
            "probability, 0.5 even beats it. Fitting a logistic recalibration on a separate 10,000 transactions "
            "brings the loss back close to the best possible.")
FORE_TEXT = (f"If the agent keeps following the submitted forecast record while the real forecast is worse, the forecast "
             f"loses money once true accuracy drops below about {F['wrong_model_breaks_even']:.2f} (symmetric errors). "
             f"With a short sales history the belief itself is uncertain: from {TEN['days']} days the agent picks another batch "
             f"{100 * (1 - TEN['bakes_200']):.0f}% of the time, from {THIRTY['days']} days {100 * (1 - THIRTY['bakes_200']):.1f}%.")
INS_TEXT = (f"A ln-utility agent stops buying the car plan above about {CAR['ln_buys_below_wealth']:,.0f} dollars of savings, and "
            f"would buy the phone plan only below about {PHONE['ln_buys_below_wealth']:,.0f}.")
EDGE_TEXT = (f"If labels are given as a plain Python list, average_utility returns {E['list_labels']:.0f} where the right "
             f"answer is {E['array_labels']:.0f}, with no error: the comparison comes from a supplied template line. "
             "The submitted posterior returns the prior unchanged for evidence that is impossible under every state.")
LIMITS = ["All transactions, utilities and probabilities are simulated or made up.",
          "The miscalibration cases are chosen distortions, not a real model; logistic recalibration matches several of them "
          "exactly, which favours it.",
          "The wrong-forecast curve assumes errors split equally between the two wrong answers.",
          "The submitted report mentions 4,813 randomized checks; their code was not in the files, so they were not re-run. "
          "The tests here use their own random problems.",
          "The browser demo is a JavaScript copy of the formulas, not the submitted Python."]


def md(rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [rows[0], ["---"] * len(rows[0])] + rows[1:])


def img(name, alt):
    return f"![{alt}](figures/anim/{name}.gif)"


bullets = "\n".join(f"- {x}" for x in LIMITS)

(ROOT / "README.md").write_text(f"""<p align="center"><img src="assets/banner.gif" alt="Oakland University student project banner" width="100%"></p>

# {TITLE}

{BY}

> Not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

Maximum expected utility, Bayes' rule, the value of information, cost-based thresholds and risk attitude. The submission is kept unchanged; the extension runs its code, tests its claims further and adds a playground.

![Assignment 4 at a glance](assets/glance.svg)

{img('bakery_belief', 'The best batch changes as the belief about demand changes')}

**Jump to:** [Playground](docs/demo.html) | [Summary](docs/SUMMARY.md) | [Follow-ups](docs/FOLLOWUPS.md) | [Notebook](notebooks/A4_extensions.ipynb) | [Slides](docs/A4_slides.pdf) | [Report](docs/A4_extension_report.pdf) | [Submitted notebook]({NB}) | [Submitted report]({REPORT})

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | Notebook, report and output figures in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: checks, follow-up experiments, animations, playground, report, slides and tests |

AI assistance (Claude) was used to build the extension.

## Results
{md(RESULTS)}

## Checking the claims
{md(CLAIMS)}

## Is the fraud saving typical?
{img('threshold_sweep', 'Average utility as the threshold moves')}

{img('fraud_seeds', 'Savings across 1,000 simulated samples')}

{SEED_TEXT}

## When the scores are not calibrated
{img('miscalibration', 'Loss per transaction under miscalibrated scores')}

{md(MT)}

{MIS_TEXT}

## When the agent's model is wrong
{img('forecast_value', 'Value of a forecast when the agent knows or does not know its accuracy')}

{FORE_TEXT}

{md(HT)}

## Risk and insurance
{img('insurance', 'Most worth paying for car insurance as savings grow')}

{md(IT)}

{INS_TEXT}

## The braking car
{img('car_camera', 'Braking decision and value of the camera as the chance of a pedestrian changes')}

## Edge cases
{EDGE_TEXT}

## Playground
{img('demo', 'The playground in use: bakery, fraud threshold and insurance')}

*A recording of the browser playground, a JavaScript copy of the formulas.*

Download [`docs/demo.html`](docs/demo.html) and open it in a browser to move the sliders yourself.

## Limitations
{bullets}

## Run
```
pip install -r requirements.txt
pytest -q tests
python src/followups.py      # under a minute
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

**Main follow-up findings.** {SEED_TEXT} {FORE_TEXT}

{md(CLAIMS)}

## Limitations
{bullets}
""")
(ROOT / "docs/FOLLOWUPS.md").write_text(f"""# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/followups.py`](../src/followups.py). Numbers: [`../results/followups.json`](../results/followups.json).

## Is the saving typical?
{SEED_TEXT}

## Miscalibrated scores
{md(MT)}

{MIS_TEXT}

## A wrong or estimated model
{FORE_TEXT}

{md(HT)}

## Other utility functions and wealth
{md(IT)}

{INS_TEXT}

## Edge cases
{EDGE_TEXT}
""")
(ROOT / "docs/SCOPE.md").write_text("""# Scope

**In scope:** running the submitted functions, repeated simulations, sensitivity checks, charts, playground and documents.

**Out of scope:** changing the submitted files, real transaction or insurance data.

**Before making this public:** the submitted notebook contains the course's assignment text and solutions, and the notebook and report contain the author's email. Check the course rules.
""")
(ROOT / "submission/README.md").write_text("""# Submitted files

Kept as handed in.

| Folder | Contents |
|---|---|
| `notebook/` | The assignment notebook with outputs |
| `report/` | IEEE-style report |
| `outputs/` | Notebook cells as images, the threshold plot and the report figures |
""")

deck = style.Deck()
deck.title_slide("Follow-up testing of Assignment 4. Built with AI assistance (Claude).")
deck.table("Submitted results", RESULTS)
deck.table("The claims, tested", CLAIMS)
deck.image("The saving across 1,000 samples", ROOT / "figures/04_fraud_seeds.png")
deck.image("Miscalibrated scores", ROOT / "figures/05_miscalibration.png")
deck.image("A forecast the agent misjudges", ROOT / "figures/02_forecast_value.png")
deck.image("Insurance depends on utility and wealth", ROOT / "figures/06_insurance.png")
deck.table("Insurance, in numbers", IT, INS_TEXT)
deck.image("When is a second look worth it?", ROOT / "figures/07_car_camera.png")
deck.bullets("Limitations", LIMITS)
deck.save(ROOT / "docs/A4_slides.pptx")
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(ROOT / "docs"),
                str(ROOT / "docs/A4_slides.pptx")], check=True, capture_output=True)

style.report(ROOT / "docs/A4_extension_report.pdf", f"{TITLE}: follow-up report", BY + " Built with AI assistance (Claude).", [
    ("What was checked", ["The submitted functions are loaded straight from the notebook and run."], CLAIMS, []),
    ("Is the saving typical?", [SEED_TEXT], None, ["03_threshold.png", "04_fraud_seeds.png"]),
    ("Miscalibrated scores", [MIS_TEXT], MT, ["05_miscalibration.png"]),
    ("A wrong or estimated model", [FORE_TEXT], HT, ["02_forecast_value.png"]),
    ("Risk and insurance", [INS_TEXT], IT, ["06_insurance.png"]),
    ("Limitations", LIMITS + [EDGE_TEXT], None, [])])
print("documents written")
