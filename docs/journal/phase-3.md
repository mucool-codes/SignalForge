# Phase 3: Predict, tune, fine-tune

**Concepts:** framing a forecast, label horizons, leakage tests, walk-forward validation,
gradient boosting, early stopping, Optuna, seed noise, calibration, SHAP, embeddings and
LSTMs, LoRA, alarm budgets, comparing with luck.

**My guesses:** not given.

**What happened:** no model clearly beat the simple Phase 2 rule on the locked months. The
final model caught 5% of episodes; the rule caught 6% with fewer false alarms.

**What surprised me:** the same LightGBM caught between 2 and 9 validation episodes depending
only on its random seed. And log messages carried 2% of the model's decisions; time and
recent history carried the rest.

**What I would do differently:** measure luck and seed noise first, before tuning anything.
