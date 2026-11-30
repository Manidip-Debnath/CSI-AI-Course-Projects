# Build and Pre-train Your Own GPT: one-page summary

Manidip Debnath, Oakland University. AI course, Assignment 2. Student coursework.

| Item | Loss (nats per character) |
| --- | --- |
| Uniform guess / unigram / bigram | 4.564 / 3.081 / 2.280 |
| Default model, 3,000 steps (target 1.00 or less) | 0.8585 |
| Baseline at the full budget (context 128, batch 32) | 0.7478 |
| Final model (context 256, batch 8) | 0.7016 (perplexity 2.017) |

**Main finding.** The final model scores 0.7016 against 0.7478 for the baseline, but on equal 128-character windows it scores 0.7532 against 0.7478. The gain is a property of the score.

| Statement in the submission | Check | Verdict |
| --- | --- | --- |
| 822,016 default and 838,400 final parameters | Model rebuilt from the notebook cells and counted | Matches |
| Final run uses 1.99e14 FLOPs, within 2e14 | Recomputed: 1.9900e+14 | Matches |
| The causal mask stops a token seeing the future | Changed later characters; earlier outputs moved by 0e+00 | Holds |
| Final setting beats the baseline on three seeds | 0.7060 +/- 0.0039 against 0.7522 +/- 0.0039 | Holds for this score |
| The gain comes from the window length, not a better model | Gain -0.0462 = scoring -0.0516 and model +0.0054 | Adds up (one seed) |
| RoPE is better at 35% of the budget | Welch p = 0.032 | Matches |
| RoPE is worse at the full budget | Welch p = 0.016 | Matches |

## Held-out test
After the submission, both settings were retrained on a lab GPU and scored on 6,084 stories not used for training or for choosing settings. On equal windows the final model showed no advantage.

| Held-out loss, 3 seeds | Baseline | Final | Final minus baseline, by seed |
| --- | --- | --- | --- |
| Both on 128-character windows | 0.7620 +/- 0.0017 | 0.7637 +/- 0.0033 | -0.0008, +0.0029, +0.0032 |
| Each on its own window | 0.7620 +/- 0.0017 | 0.7111 +/- 0.0041 | -0.0540, -0.0500, -0.0484 |

## Limitations
- The checks of the submission read its logged outputs. Retraining was done only for the later held-out test.
- The final setting was chosen by the same validation slice that produces the final score, so that score is a little optimistic.
- The score cuts text into windows of the model's own length, which favours longer contexts.
- The model-size study uses one seed. The window effect was rechecked later with three seeds.
- Three seeds per group is very few for a significance test, and several tests were run without correction.
- TinyStories is simple synthetic English; nothing here says how the choices would do on other text.
