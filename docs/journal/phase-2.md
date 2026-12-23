# Phase 2: Detect and correlate

**Concepts:** event count vectors, stratified splits, unsupervised vs supervised models,
PCA reconstruction error, TF-IDF, Isolation Forest, class weights, thresholds picked on
validation, precision vs recall, lift and base rates, holding a pattern out on later
months, and selection bias.

**My guesses:** not given.

**What happened:** HDFS was nearly solved by supervised models (F1 0.999), because its
labels follow a fixed rule over which events a block contains. BGL early warnings were
weak: only 4 of 12 strong train-month templates held up on validation.

**What surprised me:** the perfect Phase 1 precursors were written *during* incidents, not
before them. And "unusual" is not the same as "broken": Isolation Forest flagged busy
normal blocks.

**What I would do differently:** choose every setting on validation before looking at the
test split, even out of curiosity.
