![Training an MLP for Nonlinear Binary Classification, Oakland University student project](AI-Projects/Assignment1-MLP-Nonlinear-Classification/assets/banner.gif)

# AI Course Projects

<p align="left">
  <a href="https://github.com/Manidip-Debnath/CSI-AI-Course-Projects/actions/workflows/tests.yml"><img alt="CI" src="https://github.com/Manidip-Debnath/CSI-AI-Course-Projects/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="language Python" src="https://img.shields.io/badge/language-Python-887149?logo=python&logoColor=white">
  <img alt="framework PyTorch" src="https://img.shields.io/badge/framework-PyTorch-111111?logo=pytorch&logoColor=white">
  <img alt="library NumPy" src="https://img.shields.io/badge/library-NumPy-111111?logo=numpy&logoColor=white">
  <img alt="assignments 7" src="https://img.shields.io/badge/assignments-7-887149">
  <img alt="AI course Oakland University" src="https://img.shields.io/badge/AI%20course-Oakland%20University-111111">
</p>

Oakland University. Author: **Manidip Debnath**. Student coursework, not an official university publication. The OU name and logos identify the course only and remain the university's trademarks.

## Projects

| Project | What it does |
|---|---|
| [Assignment 1: MLP for nonlinear classification](AI-Projects/Assignment1-MLP-Nonlinear-Classification/) | A PyTorch network for data a straight line cannot separate, with claim checks and an interactive demo |
| [Assignment 2: build and pre-train a GPT](AI-Projects/Assignment2-NanoGPT/) | A small GPT written from scratch and trained on TinyStories, with claim checks and a run explorer |
| [Assignment 3: search and game-tree search](AI-Projects/Assignment3-Search-and-Games/) | A* route finding, minimax, alpha-beta and Monte Carlo tree search, with claim checks and a playground |
| [Assignment 4: deciding under uncertainty](AI-Projects/Assignment4-Decision-Under-Uncertainty/) | Expected utility, Bayes' rule, value of information, cost-based thresholds and risk, with claim checks and a playground |
| [Assignment 5: MDPs and reinforcement learning](AI-Projects/Assignment5-MDP-Reinforcement-Learning/) | Value iteration, TD(0) and Q-learning on a slippery ledge, with claim checks, a shared-seed finding and a playground |
| [Assignment 6: policy gradients](AI-Projects/Assignment6-Policy-Gradients/) | REINFORCE on a two-armed bandit and CartPole with three action weightings, checked over many seeds, with a playground |
| [Assignment 7: four core skills of AI](AI-Projects/Assignment7-Four-Core-Skills/) | Search, learning from data, decisions under uncertainty and reinforcement learning on a delivery robot, checked over many seeds, with a playground |

## Assignment 2: a GPT from scratch

![Saved sample from the final model being typed out](AI-Projects/Assignment2-NanoGPT/figures/anim/typing.gif)

The final model scores 0.7016 nats per character against 0.7478 for the baseline, but on equal 128-character windows it scores 0.7532: the gain comes from how the score is measured. A later test on unused text with three seeds found the same.

[Project page](AI-Projects/Assignment2-NanoGPT/) | [One-page summary](AI-Projects/Assignment2-NanoGPT/docs/SUMMARY.md)

## Assignment 3: search and games

![Uniform-cost search and A* expanding cities](AI-Projects/Assignment3-Search-and-Games/figures/anim/astar_race.gif)

A* finds the optimal routes and stays optimal on all 380 city pairs. The two changes to Monte Carlo tree search help a lot, but at 1,000 simulations they still lose some games to a perfect player.

[Project page](AI-Projects/Assignment3-Search-and-Games/) | [One-page summary](AI-Projects/Assignment3-Search-and-Games/docs/SUMMARY.md)

## Assignment 4: deciding under uncertainty

![Savings across 1,000 simulated samples](AI-Projects/Assignment4-Decision-Under-Uncertainty/figures/anim/fraud_seeds.gif)

The submitted numbers reproduce. The fraud saving of 30,380 dollars is right for its sample but low as an estimate: the middle of 1,000 samples is 36,330. A forecast is only safe to follow if its recorded accuracy is right.

[Project page](AI-Projects/Assignment4-Decision-Under-Uncertainty/) | [One-page summary](AI-Projects/Assignment4-Decision-Under-Uncertainty/docs/SUMMARY.md)

## Assignment 5: MDPs and reinforcement learning

![TD estimate with shared and separate seeds](AI-Projects/Assignment5-MDP-Reinforcement-Learning/figures/anim/td_bias.gif)

The submitted functions are correct and the numbers reproduce. In the TD(0) cells the environment and the agent share a seed, so only one of the four moves ever slips and TD learns the value of a different world.

[Project page](AI-Projects/Assignment5-MDP-Reinforcement-Learning/) | [One-page summary](AI-Projects/Assignment5-MDP-Reinforcement-Learning/docs/SUMMARY.md)

## Assignment 6: policy gradients

![Three trained policies balancing the pole](AI-Projects/Assignment6-Policy-Gradients/figures/anim/balance.gif)

The submitted ranking holds over 50 seeds: learned baseline 476, reward-to-go 278, total return 77 (mean episode length at the end of training). Some statements drawn from five seeds are too strong.

[Project page](AI-Projects/Assignment6-Policy-Gradients/) | [One-page summary](AI-Projects/Assignment6-Policy-Gradients/docs/SUMMARY.md)

## Assignment 7: four core skills of AI

![A* and uniform-cost search crossing the depot floor](AI-Projects/Assignment7-Four-Core-Skills/figures/anim/astar_floor.gif)

The 13 submitted tests pass again with the same results. Some single-run statements depend on chance or on ordering: Q-learning with epsilon 0.3 finds the best actions in 83% of 2,000 seeds.

[Project page](AI-Projects/Assignment7-Four-Core-Skills/) | [One-page summary](AI-Projects/Assignment7-Four-Core-Skills/docs/SUMMARY.md)

## Scoreboard: what testing showed

| Project | Claim or question | Result | Verdict |
|---|---|---|---|
| 1 | A linear model reaches about 77% | 77.0% for a linear network | Holds roughly |
| 1 | Without standardisation, training is slower and less accurate | 96.0% either way | Not on this data |
| 1 | The class 0 boundary is closed | It stays open on the left | Not correct |
| 1 | Two layers of 64 are comfortably enough | Much less is needed | Holds |
| 1 | Keeping the best epoch adds about one point | 96.3% on validation, 95.4% on untouched data | Score is optimistic |
| 1 | Follow-up: do ensemble votes beat one network's confidence? | 96.3% against 97.4% when answering 90% | No |
| 1 | Follow-up: does adding distance close the boundary? | Closed in 8 of 20 runs, 3 without | Not reliably |
| 2 | The final setting beats the baseline | 0.7060 against 0.7522, three seeds | Holds for this score |
| 2 | The gain means a better model | 0.7532 against 0.7478 on equal windows | No, it is the scoring window |
| 2 | Held-out test: is the final setting better on unused text? | Equal windows: 0.7637 against 0.7620, three seeds | No advantage found |
| 2 | The causal mask hides future characters | Earlier outputs moved by zero | Holds |
| 2 | RoPE helps | Better at 35% of budget, worse at full | Depends on budget |
| 3 | A* is optimal and expands less than uniform-cost | All 380 city pairs optimal; never more expansions | Holds |
| 3 | From depth 5 the cut-off player never loses | Checked against every opponent reply | Holds |
| 3 | Both MCTS changes give the best possible result | Lost 12 of 300 at 1,000 simulations, 0 at 3,000 | Needs more simulations |
| 4 | A cost-based threshold saves 30,380 dollars over 0.5 | Middle of 1,000 samples: 36,330 | Low as an estimate |
| 4 | Information is never worth less than zero | Trusting a useless forecast loses 83 dollars a day | Needs a correct model |
| 4 | A risk-averse agent buys the car insurance | With ln utility, only up to about 12,700 dollars of savings | Depends on assumptions |
| 5 | TD(0) evaluates the random policy in the specified world | With equal seeds only one move slips: value -0.628 instead of -0.595 | Seeding problem |
| 5 | Q-learning and SARSA show no reliable difference (6 seeds) | 200 seeds: Q-learning ahead by 0.004 in training return | Small difference |
| 5 | Q-learning finds a policy worth 0.5416 or more | 98.5% of 200 runs | Usually |
| 6 | Learned baseline beats reward-to-go, which beats total return | 50 seeds: 476, 278, 77 | Holds |
| 6 | With the total return no seed exceeds 107 steps | 18% of 50 seeds do; the best reaches 268 | True for 5 seeds only |
| 6 | The best constant baseline is the expected reward | 0.42 against 0.58 when one arm is chosen 90% of the time | Only at 50/50 |
| 7 | Q-learning with epsilon 0.3 finds the best actions | 83% of 2,000 seeds; epsilon 0.5: 100% | Usually |
| 7 | The Manhattan heuristic expands 40 depot cells | 25 to 40, depending on how ties are broken | Depends on tie order |
| 7 | Tree search picks the winning move | 100% at 7 matches, 52% at 16, with 300 iterations | Larger games need more |

Details: [follow-up experiments](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/FOLLOWUPS.md) | [held-out test of the GPT](AI-Projects/Assignment2-NanoGPT/docs/RETRAIN.md) | [trained GPT playground (download, then open)](AI-Projects/Assignment2-NanoGPT/docs/playground.html) | [search and tic-tac-toe playground (download, then open)](AI-Projects/Assignment3-Search-and-Games/docs/demo.html) | [decision playground (download, then open)](AI-Projects/Assignment4-Decision-Under-Uncertainty/docs/demo.html) | [slippery ledge playground (download, then open)](AI-Projects/Assignment5-MDP-Reinforcement-Learning/docs/demo.html) | [policy gradient playground (download, then open)](AI-Projects/Assignment6-Policy-Gradients/docs/demo.html) | [four skills playground (download, then open)](AI-Projects/Assignment7-Four-Core-Skills/docs/demo.html) | [template for the next assignment](AI-Projects/_Assignment-Template/)

[Assignment 1 project page](AI-Projects/Assignment1-MLP-Nonlinear-Classification/) | [One-page summary](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/SUMMARY.md)

## See it

![Boundary forming during training](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/anim/training_64.gif)

*A fresh training run of the submitted 64-64 architecture on an 80/20 split; not the saved submitted weights.*

![Behaviour outside the training data](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/anim/04_outside_data.gif)

![Interactive demo](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/anim/demo_playground.gif)

## When the model should say "don't know"

Skipping the rows where ten networks disagree raised accuracy on the answered rows from 95.2% to 96.3%, while still answering 97.2% of them. Far from the data, disagreement is not enough: 87% of far-away grid points still got a unanimous answer, so the demo also greys out far areas.

![Where the model should not answer](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/anim/11_dont_know.gif)

## Assignment 1 at a glance

| Measure (rerun of the submitted cells) | Value |
|---|---|
| Validation accuracy | 95.50% |
| AUC | 0.9748 |
| Five-fold cross-validation | 95.6% (std. dev. 0.8%) |

The test set has no labels, so test accuracy is unknown.

## Where things are

| What | Link |
|---|---|
| Code | [src/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/src/), [tests/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/tests/) |
| Submitted notebook | [notebook](AI-Projects/Assignment1-MLP-Nonlinear-Classification/submission/assignment1_manidipdeb_notebook.ipynb) |
| Extension notebook | [notebooks/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/notebooks/) |
| Submitted report | [report](AI-Projects/Assignment1-MLP-Nonlinear-Classification/submission/assignment1_manidipdeb_report.pdf) |
| Extension report | [report](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/A1_extension_report.pdf) |
| Slides | [PowerPoint](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/A1_slides.pptx), [PDF](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/A1_slides.pdf) |
| Outputs | [predictions](AI-Projects/Assignment1-MLP-Nonlinear-Classification/submission/assignment1_manidipdeb_predictions.csv), [figures/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/figures/), [results/](AI-Projects/Assignment1-MLP-Nonlinear-Classification/results/) |
| Interactive demo (download, then open) | [demo.html](AI-Projects/Assignment1-MLP-Nonlinear-Classification/docs/demo.html) |

## Run

From the Assignment 1 folder, with the course data in `data/` (it is not stored here):

```bash
pip install -r requirements.txt
python src/experiments.py
python src/more_experiments.py
pytest -q tests
```

Everything outside `submission/` was added later, with AI assistance (Claude).
