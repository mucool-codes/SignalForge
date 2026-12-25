# Phase 3 report: predicting BGL incidents

**Short version: we could not reliably predict BGL incidents an hour ahead, and that is the
finding.** On the locked test months our chosen model caught 5% of episodes. The simple
Phase 2 rule caught 6% with fewer than half the false alarms. The exit gate ("beat the rule")
was **not met**.

Notebook: [04_phase3_results.ipynb](../../notebooks/04_phase3_results.ipynb)

## The question we asked

Every 5 minutes: does a new alert episode start **5 to 60 minutes from now**? Features use
only the past, and a test proves it: it rewrites the future and checks that no feature moves.
The plan said 30 minutes; I used 60 because it matches the Phase 2 numbers we compare with
and gives twice as many positive examples.

Train June to September (366 episodes), validation October to 14 November (112), test 15
November to January (136, opened once). Alarm thresholds were set on validation to allow at
most 1 false alarm per day.

## Results on the locked test months

![Episodes caught](phase-3/episodes_caught.png)

| Model | Episodes caught (of 136) | False alarms per day | Alarms that were right | PR-AUC | Chance luck does as well |
| --- | --- | --- | --- | --- | --- |
| Rule: the 4 Phase 2 templates | 8 (5.9%) | **0.44** | **27%** | 0.101 | 0.2% |
| Logistic regression | 21 (15.4%) | 1.83, over budget | 19% | 0.113 | under 0.2% |
| Random forest | 7 (5.1%) | 0.80 | 15% | 0.132 | 14% |
| LightGBM, one seed | 12 (8.8%) | 1.49, over budget | 14% | 0.120 | 12% |
| **LightGBM, 20 seeds averaged (chosen before the test)** | 7 (5.1%) | 1.09, over budget | 11% | 0.118 | 36% |
| LSTM | 10 (7.4%) | 0.62 | 24% | 0.118 | 0.2% |
| LoRA language model | 10 (7.4%) | 1.03, over budget | 16% | 0.125 | 7% |
| Random guessing | 4.3 (3.2%) | 0.77 | 10% | 0.093 | |

The last column compares each model with random alarms at the same number of alarms.

- **The rule, logistic regression and the LSTM are better than luck.** The others may not be.
- **The LSTM is the only trained model that stayed within budget and caught more than the
  rule**, but by 2 episodes, from one training run. That is not enough to call it better.
- **Logistic regression caught the most, but rang almost twice as often as allowed.** On
  validation it looked no better than the rule, so choosing it now would be choosing a
  winner after seeing the answers.
- Typical warning time was 18 to 43 minutes.

## Why it is this hard

1. **Most incidents have no visible lead-up.** 63% of validation episodes start with a
   machine check, a hardware fault, mostly on a single node, and only 3 of those 70 were
   caught by single-seed LightGBM.
2. **The log messages barely help.** SHAP shows message templates carry 2% of the model's
   decisions. Time of day, time since the last episode and recent episode counts carry most
   of it: incidents come in clusters.

![What drives the score](phase-3/shap.png)

3. **366 training episodes is very little.** The same LightGBM, retrained with 5 different
   seeds, caught 2, 4, 3, 9 and 9 validation episodes. Averaging 20 copies removes that
   lottery, and also removes the lucky score.

## What each step taught us

**Tuning.** Optuna tried 40 settings on three walk-forward blocks. The best one stops after
only 10 small trees: the model runs out of real signal almost at once.

**Calibration.** In the riskiest fifth of steps an episode followed 13% of the time, against
6% in the safest fifth. The predicted risks only range from 10% to 12%.

![Calibration](phase-3/calibration.png)

**LSTM.** It learned the training months better on every pass and new months no better: a
textbook overfit.

![LSTM overfitting](phase-3/lstm_overfit.png)

**LoRA.** We trained 66,562 of 28.8 million weights (0.2%) on a CPU, using a balanced subset
of 6,850 examples. Validation was best after the first pass and then fell.

**Error analysis.** The biggest group of misses was machine checks on one node. Training
without them did not help beyond seed noise, so that change was not kept.

**Wide incidents.** For the 62 test episodes that hit 5 or more racks in their first 10
minutes, the rule caught 3 and the LSTM 4.

## Your guesses vs what happened

| Question | Your guess | Result |
| --- | --- | --- |
| Share of episodes LightGBM catches | not given | **5%** averaged over 20 seeds, 9% with one lucky seed |
| Most important signal | not given | **Time of day and time since the last episode**, almost tied |
| LightGBM vs logistic regression | not given | **No clear winner:** PR-AUC 0.118 vs 0.113 |

## Limits

- Differences of 2 or 3 episodes are noise. The LSTM and LoRA were trained with one seed.
- LoRA saw a reduced training set; a GPU run on all steps could differ.
- I corrected the "luck" column after the test was opened, because the first version
  flattered models that ring more often. No model or threshold changed.

## Decisions for Phase 4

1. The **rule stays the alarm**, because no trained model earned its place. LightGBM's score
   and its SHAP reasons can be shown as context, marked as weak evidence.
2. The agents' real value is explaining and investigating incidents quickly, not promising
   to foresee them.
3. A better question to try: **which node fails next?** On train, the failing node had
   written a normal log line in the previous hour 2.7% of the time, against 0.3% for other
   nodes. That is 9 times more often, though still rare.
