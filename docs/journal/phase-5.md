# Phase 5: Running it like a real tool

**Concepts:** batch and streaming, replay, APIs, server-sent events, data drift, PSI, retraining
schedules, containers.

**My guesses:** not given.

**What happened:** the live engine matched all 614 incidents and 30 test warnings. All 7 test
weeks were full of reworded messages, while the usual counts looked normal. A LightGBM model left
alone never rang again. Retrained monthly on the last 60 days it caught 9 of 247, still fewer
than the rule's 13.

**What surprised me:** the log changed its wording on the day our test months began, and nobody
would have noticed from the charts of counts.

**What I would do differently:** check for new messages before trusting any test score, and try
the one-command start from an empty folder much earlier.
