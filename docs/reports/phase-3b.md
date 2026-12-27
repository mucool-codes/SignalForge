# Phase 3b report: fixing the Phase 3 mistakes

**Short version: the simple rules still win.** The LSTM and LoRA lead was luck. Stricter alarm
limits work for every model except the LSTM. Asking which chip fails next does not help with
machine checks, but a simple watch list does catch chips that keep failing.

Notebook: [06_phase3b_results.ipynb](../../notebooks/06_phase3b_results.ipynb). Run with `make phase-3b`.

**This is a second look.** The test months (15 November to January) were already opened in
Phase 3, so they are weaker evidence now. Every choice below was made on data before 15
November and committed before the test months were scored. The chip question had never been
scored on them.

## Fix 1: was the LSTM and LoRA lead real? No

Phase 3 trained each once, and both caught 10 of 136 test incidents against the rule's 8. We
retrained each with 10 random seeds and changed nothing else.

![One dot per seed](phase-3b/seeds.png)

| | Incidents caught (lowest, median, highest) | False alarms per day (median) | Seeds within 1 a day | Seeds within 1 a day that beat the rule |
| --- | --- | --- | --- | --- |
| Rule | 8 | 0.44 | | |
| LoRA, 10 seeds | 6, 9, 11 | 0.96 | 5 of 10 | **1 of 10** |
| LSTM, 10 seeds | 3, 19, 55 | 2.10 | 4 of 10 | **1 of 10** |

- **55 caught is not a good score.** That LSTM rang 7.2 false alarms a day. Random alarms at
  that rate catch about 42.
- **The LSTM is unstable on new months.** With seed 48, 1.3% of validation moments scored above
  the alarm limit, but 27% of test moments did. The input that moved most between the two
  periods is the number of alert lines in the last day, though we did not prove it is the cause.
- **Both do learn something small.** PR-AUC was 0.114 (LSTM) and 0.119 (LoRA) at the median,
  against 0.092 for guessing. It is not enough to be useful.

## Fix 2: stricter alarm limits

We replayed "set the limit on 30 days, then meet the next 30 days" six times inside the
earlier months, with three models. Setting the limit for 1 false alarm a day kept the budget
in 15 of 18 replays. Setting it for **0.5** kept it in 17 of 18, our bar of 90%.

![How strict must it be](phase-3b/alarm_margin.png)

On the test months:

![Stricter limits on the test months](phase-3b/stricter_limits.png)

| Model | False alarms per day, old limit | Stricter limit | Incidents caught, old limit | Stricter limit |
| --- | --- | --- | --- | --- |
| Logistic regression | 1.83 | **0.76** | 21 | 5 |
| LightGBM, 20 seeds | 1.09 | **0.62** | 7 | 5 |
| Random forest | 0.80 | **0.64** | 7 | 7 |
| LoRA, median of 10 | 0.96 | **0.34** | 9 | 5 |
| LSTM, median of 10 | 2.10 | 1.26, over budget | 19 | 12 |

- **It works for all but the LSTM.** All 10 LoRA seeds are now within budget, up from 5. For the
  LSTM it is only 5 of 10, up from 4: a margin cannot fix a model whose scores jump.
- **The price is fewer catches.** With the stricter limit, no model that stays within budget
  catches more than the rule's 8.
- The choice of 0.5 rests on few, overlapping replays: 0.6 missed the bar by one replay.

## Fix 3: which chip fails next?

Every midnight we list the 20 chips (of about 66,000) most likely to fail in the next 24
hours. An incident is caught if a chip that starts it is on the list. The rule ranks chips by
how many of the last 30 days they had an alert. The models also see each chip's own messages
and its neighbours.

![Incidents on the watch list](phase-3b/chips.png)

| Incidents that start on | Period | Rule | Logistic regression | LightGBM | Random I/O chips |
| --- | --- | --- | --- | --- | --- |
| One chip, machine check | Aug to mid-Nov | 0 of 123 | 1 | 1 | 0 |
| | Test | 0 of 14 | 1 | 0 | 0 |
| One chip, other fault | Aug to mid-Nov | **14 of 51** | 3 | 2 | 2 |
| | Test | **13 of 20** | 3 | 4 | 0 |
| Many chips | Aug to mid-Nov | 59 of 139 | 44 | 62 | 80 |
| | Test | 60 of 99 | 59 | 53 | 58 |

- **Machine checks cannot be predicted this way.** The 189 single-chip machine checks hit 173
  different chips, so a chip's past says almost nothing. Its own messages did not help either.
- **The rule finds repeat offenders.** All its single-chip catches come from two I/O chips.
  `R00-M0-NC-I:J18-U11` alone caused 26 single-chip incidents between July and December. The
  practical advice is "repair this chip", not "predict the future".
- **"Many chips" is an illusion.** The list seems to catch 60%, but 20 random I/O chips do
  too: these incidents hit many I/O chips at once.
- **The trained models lost to the rule.** One cause we fixed: the first version almost never
  showed them a chip with a bad history that stayed healthy. It barely changed the result.

## Your guesses vs what happened

| Question | Your guess | Result |
| --- | --- | --- |
| LSTM seeds that catch more test incidents than the rule | not given | **7 of 10**, but only 1 of those stayed within budget |
| Any model above 5% of machine checks with a 20-chip list | not given | **No on the earlier months** (at most 1 of 123). On test, 1 of 14, a single incident |
| Limit needed to stay under 1 a day | not given | **0.5** |

## Decisions

1. The Phase 2 rule stays the incident alarm.
2. Trained models set their limit at 0.5 false alarms a day, not 1.
3. The repeat-offender list is worth showing in the Phase 5 dashboard, described as "chips that
   keep failing".
4. We stop trying to predict machine checks from this log.
5. No Thunderbird confirmation run: no trained model won, so there is nothing to confirm.
