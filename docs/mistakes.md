# Mistake log

Every bug, bad assumption, leaked label or overfit model gets a row. Newest first.

| Date | What went wrong | How we noticed | Root cause | Lesson / rule added |
| --- | --- | --- | --- | --- |
| 2026-12-26 | Gemini raised 6 false alarms on 15 quiet times | Read every wrong report in round 1 | The prompt never said that a user's own mistake or planned service is not an incident | Tell an LLM what does not count, and retest on new cases, not on the ones you just read |
| 2026-12-26 | Gemini said "high" confidence on all 60 reports, 10 of them wrong | Counted right answers per confidence level | An LLM's stated confidence is just more text | Never show or use an LLM's own confidence without checking it against results |
| 2026-12-26 | The practice cases were too easy: 12 of 12, then 22 of 30 on the test | Compared practice and test scores | Only 12 practice cases, few with user errors | Put the hard, tempting cases into the practice set |
| 2026-12-26 | The first "beats luck" column flattered models that ring more often | Logistic regression looked best on test, at 1.8 false alarms per day | Compared every model with random alarms at a fixed budget, not at its own alarm count | Compare a model with random alarms at the same number of alarms. (Fixed after the test was opened; no model or threshold changed.) |
| 2026-12-26 | LightGBM looked like the clear validation winner with 8 episodes | Retrained it with 5 seeds: 2, 4, 3, 9 and 9 episodes caught | One lucky seed, on only 112 validation episodes | Repeat small-data results over several seeds before believing a ranking |
| 2026-12-26 | Alarm thresholds set for 1 false alarm per day gave up to 1.8 per day on test | Compared false alarms per day on validation and test | Behaviour changed between months, and the threshold was never updated | A threshold drifts too: monitor it and re-set it regularly (Phase 5) |
| 2026-12-23 | Looked at test scores while trying PCA settings | Caught it before choosing | Printed test results in an exploratory loop | Exploratory loops print validation scores only. (Validation chose the same 4 components, so the result stands.) |
| 2026-12-23 | Called `fetchone()` on a DuckDB relation again | Crash | Same API change as 2026-12-14, repeated from habit | Use `con.execute(sql).fetchone()`; never `con.sql(...).fetchone()` |
| 2026-12-23 | Phase 1 "precursors" such as MACHINE CHECK turned out to be part of incidents | Excluding lines inside active episodes made them vanish | Counted lines written during an incident as warnings of it | Warnings must come from quiet time, 5+ minutes before the episode |
| 2026-12-18 | 306 BGL lines parsed into the wrong columns while checks reported 0 failures | A log level called `Kill` showed up in the level counts | Lines with an unknown node (`-`) have one field fewer; the regex accepted any field | After parsing, look at the distinct values of each column, and restrict fields to known values |
| 2026-12-18 | The first 10% of BGL showed a 41% alert rate, not 7% | Compared the slice with the full file | One rack wrote 152,183 alert lines on 11 June 2005, early in the file | A slice from the start of a file is not a fair sample: say so whenever a slice is used |
| 2026-12-18 | Drain3 would not install next to MLflow | Dependency resolver error | Drain3 pins an old `cachetools` | Override the pin in `pyproject.toml` and write down why |
| 2026-12-14 | MLflow refused to start with a `./mlruns` folder | Crash on the first run | New MLflow versions retired the plain-folder backend | Use `sqlite:///mlflow.db` for MLflow tracking |
| 2026-12-14 | Quality checks crashed calling `fetchone()` on a DuckDB query | Crash on the first run | DuckDB changed its API; code was written from memory of an older version | Run code end to end on the sample before calling a step done |
