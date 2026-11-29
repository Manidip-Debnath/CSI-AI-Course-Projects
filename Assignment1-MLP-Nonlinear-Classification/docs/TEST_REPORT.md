# Test report

| Check | Result |
|---|---|
| `pytest -q tests` with the course data | 7 passed |
| `pytest -q tests` without the course data | 6 passed, 1 skipped (rerun of the submission) |
| Rerun of the submitted cells | Same validation accuracy, confusion matrix and all 1,500 test predictions |
| Demo: browser probabilities against Python, 500 points | Largest difference below 1e-6 |
| Demo in headless Chrome | Training, linear setting and CSV loading ran with no script errors; no sideways scrolling at 390 px |
