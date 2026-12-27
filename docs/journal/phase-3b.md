# Phase 3b: Fixing the Phase 3 mistakes

**Concepts:** seed variance, distribution shift, safety margins on thresholds, choosing a fair
baseline, ranking and watch lists, negative sampling, second looks at a test set.

**My guesses:** not given.

**What happened:** the LSTM and LoRA lead over the rule was luck. A stricter limit (0.5 false
alarms a day) kept every model within budget except the LSTM. A list of chips with the most
alert days caught 13 of 20 single-chip faults that were not machine checks, all from two chips.
Machine checks stayed unpredictable.

**What surprised me:** the same LSTM rang 0.6 times a day with one seed and 8 times with
another. And 20 random I/O chips "catch" 60% of the big incidents.

**What I would do differently:** split a promising signal by incident type before building on
it. The "9 times more likely" clue from Phase 3 said nothing useful about machine checks.
