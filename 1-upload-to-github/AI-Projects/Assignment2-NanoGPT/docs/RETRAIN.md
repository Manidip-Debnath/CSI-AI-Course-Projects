# Retraining kit: a fair test, attention viewer, playground and learning replay

Added after the submission, with AI assistance (Claude). **It has not been run on the full model yet, so there are no results here.** Only a tiny code check on stand-in text has been run.

## What it does
| Item | How |
| --- | --- |
| Fair test | Retrains the baseline and final settings with 3 seeds each, then scores both on text not used for training or for choosing settings |
| Same window | Scores both on 128-character windows, and also on each model's own window |
| Playground | Writes `playground.html`, which runs the final model in the browser |
| Attention viewer | In the same page: click a character to see which earlier ones got attention |
| Learning replay | In the same page: samples saved during training, from step 0 to the end |

The held-out text is bytes 40-45 MB of the TinyStories training file. The submission trained on the first 40 MB and chose settings on the validation file. Stories that repeat a training story exactly are dropped.

## Run it in Google Colab
1. Open [`notebooks/A2_retrain_colab.ipynb`](../notebooks/A2_retrain_colab.ipynb) in Colab.
2. Choose Runtime, Change runtime type, GPU.
3. Run the cells, and upload `gpt_retrain_kit.zip` when asked.
4. Download the results zip.

The submitted notebook logged 2.9 minutes for one final-setting run on its GPU. The kit does six runs, so expect longer, depending on the GPU.

## Reading the result
Look at `window_128` in `scores.json`. A negative `final_minus_baseline_by_seed` means the final model did better for that seed. Three seeds are few, so report the individual gaps along with the mean. Whatever the result, it does not change the submitted work.
