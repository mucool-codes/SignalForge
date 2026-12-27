# Phase 5 report: running it like a real tool

**Short version: the live replay gives exactly the offline answers, the log changed its wording
in mid-November, and monthly retraining does not make a trained model beat the simple rule.**

Start it with `docker compose up` and open <http://localhost:8000>. The first start downloads
and prepares the data, about 10 minutes on 4 cores. The data format is in [service.md](../service.md).

## 1. Live replay: same answers as offline

Offline code sees the whole log at once. The live engine gets each line only when the replay
clock reaches it, so this comparison is also a strong test for leakage.

| | Offline | Live |
| --- | --- | --- |
| Incidents, June to January | 614 | **614, same start, end and size** |
| Early warnings, test months | 30 | **30, at the same minutes** |
| Test incidents warned about, of 136 | 8 | **8** |
| False alarms per day, test months | 0.44 | **0.44** |

An incident starts at the first line BGL's operators marked as an alert. A real installation
would need its own trigger. We also sort late lines into place, which a real stream cannot do.

## 2. Drift: the counts look normal, the messages do not

![Drift per week](phase-5/drift.png)

- **All 7 test weeks have far more new kinds of message than any training week** (92 to 115,
  against at most 14). They start on 15 November and jump on the 17th.
- **Many are old messages with new wording.** `ddr errors(s) detected and corrected` became
  `ddr error(s) detected and corrected ... over 389 seconds`. That looks like a software update,
  though the log does not say so.
- **The usual check would have missed it.** Counts per hour, errors and incidents were no odder
  than in the training months in any of the 7 weeks.
- **The rule was lucky.** Its four messages kept their wording. A rule built on a reworded
  message would have gone silent without any error.
- **Normal is not calm.** A common guide calls a PSI above 0.25 a big change. Every ordinary
  training week here scores above 0.5, so we compare with the oddest training week instead.

This also changes how to read Phase 3: its test months began on the very day the wording changed.

## 3. Retraining every month

Trained once on data before October and left alone, against retrained on 1 October, 1 November
and 1 December, with a renewed list of known messages. Limits aim at 0.5 false alarms a day.

![Retraining](phase-5/retraining.png)

| Model | Version | Incidents warned about, of 247 | Same number of random alarms | False alarms per day |
| --- | --- | --- | --- | --- |
| **Rule** | never changes | **13** | 6 | 0.62 |
| LightGBM | left alone | 0 | 0 | 0 |
| | retrained, all data | 3 | 3 | 0.36 |
| | retrained, last 60 days | 9 (6 to 11 over 5 runs) | 4 | 0.41 |
| Logistic regression | left alone | 1 | 2 | 0.28 |
| | retrained, all data | 4 | 4 | 0.45 |
| | retrained, last 60 days | 4 | 3 | 0.33 |

- **LightGBM left alone went silent.** Its scores never reached its September limit again.
- **Forgetting helped, more data did not.** The last 60 days beat the full history for LightGBM.
- **What aged was mostly the alarm limit.** The silent model still ranked moments slightly better
  than the retrained ones (PR-AUC 0.124 against 0.114; guessing gives 0.092).
- **The rule still wins, so it stays the alarm.** This is a weaker test than usual: these months
  were already opened in Phase 3, and LightGBM's settings were tuned partly on October.

## 4. Packaging

We ran the container with an empty data folder. The first try failed: preparing the data quietly
needed a small file that already existed on our machine. After the fix it built the same
incidents, warnings and model inputs as ours, and showed the right numbers for 21 November.

## Your guesses vs what happened

| Question | Your guess | Result |
| --- | --- | --- |
| Test weeks that look clearly different, of 7 | not given | **7** by message kinds, **0** by counts |
| Does monthly retraining catch more? | not given | **More for LightGBM on recent data, but fewer than the rule** |
| False alarms a day before you ignore the tool | not given | The rule rings falsely about once every 2 days |

## Decisions

1. The rule stays the alarm. If a model is ever used, retrain it monthly on the last 60 days.
2. Watch for new kinds of message, not only for changed counts.
3. We dropped Evidently: its current version does not start with our pandas version, and the
   check we need is a few lines.
4. The dashboard is our own page, not Streamlit.

Further reading: [Concept drift](https://en.wikipedia.org/wiki/Concept_drift).
