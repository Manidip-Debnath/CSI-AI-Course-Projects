# Policy Gradients: REINFORCE from a Bandit to CartPole

Author: Manidip Debnath (manidipdeb@oakland.edu)

This package contains the completed assignment notebook, a 7-page IEEE report about it, and the saved outputs and
verification evidence. Everything below was produced from the same code.

## Contents

```
README.md
notebook/
  policy_gradients_completed.ipynb   Completed notebook (all 11 TODOs, Q1-Q5 answered), saved WITH outputs
  policy_gradients_completed.html    Same notebook rendered to HTML (open in any browser; outputs and plots included)
report/
  IEEE_report_From_Bandits_to_Balancing_Poles.pdf   Compiled 7-page IEEE report
  latex/                             Overleaf-ready source: main.tex, references.bib, figures/ (vector PDFs), figure_data/
output/
  notebook_printed_outputs.txt       All printed outputs of the notebook (11 test confirmations, tables, summary line)
  notebook_plots/                    The three plots the notebook produced (PNG)
  verification/                      Independent verification of the code (report, scripts, results)
```

## Notebook

- All 11 test cells print `TODO k passed`, no cell raises an error, and the final summary cell prints.
- Run it: open in Jupyter or Google Colab (needs only NumPy, Matplotlib and PyTorch, CPU only; about 2 minutes in total)
  and use Restart and Run All. The saved outputs come from NumPy 2.2.6 and PyTorch 2.7.0 (CPU).
- Key results (from the saved outputs):
  - Bandit: the variance of the one-pull gradient estimate is 0.1225 (b = 0), 0.0756 (b = 0.25), 0.0600 (b = 0.5), 0.0756 (b = 0.75), 0.1225 (b = 1).
  - Bandit learners, mean final pi(B): 0.896 (alpha 0.5, b 0), 0.956 (alpha 0.5, b 0.5), 0.566 (alpha 10, b 0); 43.4% of the alpha = 10 runs end on the worse arm.
  - CartPole, mean episode length over the last 50 episodes, 5 seeds: 61.8 (total return), 202.3 (reward-to-go), 456.5 (learned baseline).
- **Reproducibility note:** the bandit results are identical on every machine, but CartPole results depend on the
  machine and build (floating-point differences are amplified by sampling and training). On another machine the CartPole
  numbers shift (for example 198.7 / 484.0 for the last two variants); the ordering
  baseline > reward-to-go > total return does not. If you re-run the notebook, re-read the answers to Q3(a) and Q4(a)
  against the new outputs before submitting.

## Report

- `report/IEEE_report_From_Bandits_to_Balancing_Poles.pdf` is the compiled report (IEEEtran, two columns, 7 pages, 8 figures including 3 TikZ diagrams, 7 tables, 12 references).
- To rebuild it: upload the contents of `report/latex/` to Overleaf (compiler pdfLaTeX, main document `main.tex`), or run
  `latexmk -pdf main.tex` locally (needs the IEEEtran class and TikZ).
- Data provenance: the bandit figures are produced by the notebook's own functions; the CartPole tables, per-seed plot and
  weight statistics come from the notebook's saved outputs; the CartPole training curves (Fig. 5) come from a re-run of the same
  code and seeds on other hardware, as stated in the figure caption and Table VI.
- The 12 references were typed from memory: check volume and page numbers before formal submission.

## Verification (output/verification)

- `verification_report.md`: full report. Summary: 104,503 randomized test cases on the 11 graded functions against
  independent references (autograd, closed forms, a separate simulator) with 1 flagged case that was a too-tight test
  tolerance, not a code error; the expected REINFORCE gradient matches the exact gradient of a small MDP to about 1e-8;
  20 deliberately injected bugs were all detected.
- To re-run (about 2 minutes each, needs NumPy, PyTorch, Matplotlib):
  `cd output/verification && python3 stress.py ../../notebook/policy_gradients_completed.ipynb`
  and `python3 exact_and_mutants.py`. `stress_results.json` holds the saved results of the stress test.

## Before you submit

1. Confirm your course allows AI assistance and, if it expects the written answers in your own words, rephrase them.
2. Keep the notebook saved with its outputs (it is).
3. Check the report author block and the reference details.
