# Phase 2 results: detect (HDFS) and correlate (BGL)

Run `make phase-2` (about 30 seconds after Phase 1), then `make notebooks` for the charts in
`notebooks/03_phase2_results.ipynb`. All runs are in MLflow under `phase-2-hdfs-detect`
and `phase-2-bgl-correlate`.

## Part A: HDFS anomaly detection

Each block became a row of 47 template counts. Blocks were split 60/20/20 at random,
stratified so every part has 2.93% anomalies. Thresholds were picked on validation; the
scores below are on the test split (115,015 blocks, 3,369 anomalous).

![HDFS model ladder](phase-2/hdfs_ladder.png)

| Rung | Model | Precision | Recall | F1 | PR-AUC | False alarms | Missed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Rule: template never seen in a normal training block | 1.000 | 0.226 | 0.369 | 0.249 | 0 | 2,608 |
| 1 | PCA on TF-IDF counts, 4 components | 0.945 | 0.705 | 0.808 | 0.808 | 139 | 993 |
| 1 | Isolation Forest | 0.591 | 0.879 | 0.707 | 0.755 | 2,053 | 407 |
| 2 | Logistic regression | 0.992 | 0.999 | 0.995 | 0.997 | 27 | 4 |
| 2 | Random forest | 0.998 | 1.000 | 0.999 | 1.000 | 6 | 1 |

Every rung beats the one below, so the Phase 2 exit gate is met.

**The rule is precise but blind.** 28 templates never appear in a normal training block,
and seeing any of them is a sure sign of trouble (0 false alarms). But 77% of failing
blocks never write one of them.

**Without labels, PCA wins after one fix.** The first PCA version (standardised counts,
95% of variance) reached F1 0.556. Switching to TF-IDF weighting, as in the original 2009
HDFS paper, and choosing 4 components on validation raised it to 0.808. Isolation Forest
catches more failures but raises 2,053 false alarms. Error analysis showed why: it flags
*unusual* normal blocks, such as busy ones (31% of its false alarms have over 30 lines,
vs 3% of normal blocks). **Unusual is not the same as broken.**

**Is 0.999 too good to be true? Mostly it is real, and here is why.**
- The labels were made by hand-written rules over which events a block contains. Only 126
  different "template sets" exist in 345k training blocks, and 98.9% of blocks have a set
  that always carries the same label. A model only has to learn that rule.
- Only 14 of 115,015 test blocks have a template set never seen in training.
- A time-based split (train on the first 60% of blocks by time) gives the same picture:
  random forest F1 0.998, logistic regression 0.995. So it is not a random-split leak.
- A three-question decision tree already reaches F1 0.86. Its first question is
  "is `Received block ... of size ...` missing?". A missing normal step is the strongest
  sign of a failing block.

**The few random forest errors** (6 false alarms, 1 miss) are busy replication blocks with
`Got exception while serving`. They look like the failing ones, so these may be label
noise rather than model mistakes.

## Part B: BGL early warnings

BGL is split by time: train June to September 2005 (366 episodes), validation October to
14 November (112), test 15 November to January (136, locked for Phase 3). Patterns were
mined on train only. A warning must arrive 5 to 60 minutes before an episode starts, and
lines written during an incident do not count as warnings of it.

At a random quiet minute there is a 13.2% chance an episode starts 5 to 60 minutes later
(8.4% in validation). **Lift** compares a signal with that base rate: 2 means twice as
likely.

**The Phase 1 "precursors" were part of the incidents.** `MACHINE CHECK`, `floating point`
and `Found invalid node ecid` looked like perfect warnings in Phase 1. Once lines inside
an active episode are excluded, they almost vanish (2 to 3 firings each). They were
written *during* incidents, not before them.

**Single templates are weak warnings, and most do not survive the next months.** 12
templates have lift of at least 2 on train. On validation only 4 still beat the random
level by more than 1.5 times:

![Do train warnings hold up?](phase-2/bgl_precursor_holdout.png)

| Template (kept after validation) | Train lift | Validation lift | Median warning |
| --- | --- | --- | --- |
| `external input interrupt ... number of corrected SRAM errors ...` | 2.5 | 3.0 | 37 min |
| `Node card is not fully functional` | 2.1 | 2.6 | 46 min |
| `Can not get assembly information for node card` | 2.2 | 2.6 | 45 min |
| `Node card status: no ALERTs are active ...` | 2.2 | 2.6 | 45 min |

The system-restart messages (`BGLMaster has been started`, `ciodb has been restarted`)
had lift 3 to 3.6 on train but only 1.2 on validation: real once, not a lasting rule.

**What the warnings cover:**

| Signal | Period | Episodes warned | Precision | False warnings per day |
| --- | --- | --- | --- | --- |
| 12 strong train templates | train | 12% | 32% | 0.66 |
| 12 strong train templates | validation | 6% | 17% | 0.89 |
| 4 kept templates | validation | 5% | 23% | 0.51 |
| Any template rate spike (3 standard deviations above its last 24 hours) | train | 43% | 16% | |
| Any template rate spike | validation | 38% | 11% | |

The 4 kept templates were chosen *using* validation, so their validation numbers are
optimistic. Only the Phase 3 test months give an honest score.

**Sequences.** Ordered pairs ("A then B within 10 minutes") gave lifts up to 4.8 on train,
such as `BGLMaster started` then `mmcs_db_server started`. Almost none occur again in
validation: with 6 to 15 firings each, they are mostly memorised one-off events.

**Spread.** In the first 10 minutes of an episode, 52% stay on a single node and 28% already
reach 5 or more racks (system-wide events):

![Episode spread](phase-2/bgl_spread.png)

## Your guesses vs what happened

| Question | Your guess | Result |
| --- | --- | --- |
| Best HDFS F1 | not given | **0.999** (random forest), for the reasons above |
| No-label models beat the rule? | not given | **Yes:** PCA 0.808 and Isolation Forest 0.707 vs 0.369 |
| Share of BGL episodes with a warning 5+ minutes ahead | not given | **5 to 12%** from strong single templates; 38 to 43% if any rate spike counts, but with low precision |

## Decisions for Phase 3

1. No single signal predicts BGL episodes well, so Phase 3 must **combine many weak
   signals**: template counts and rate spikes over the last 60 minutes, the 4 kept
   templates, time since the last episode, and node-card health messages.
2. Expect modest scores. The honest target is to beat these numbers on the locked test
   months: 5 to 12% of episodes warned, and 0.5 to 0.9 false warnings per day.
3. Episodes that start on 5+ racks at once may be impossible to predict from logs. Score
   them separately.
4. HDFS detection is done: random forest will be saved to the MLflow model registry as the HDFS
   detector when the agents need it (Phase 4), with PCA as the no-labels fallback.
