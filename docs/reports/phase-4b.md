# Phase 4b report: fewer false alarms, honest confidence

**Short version: on 60 new moments the new version rang 1 false alarm in 30 quiet times, rang for
28 of 30 incidents, and its "high" confidence was right 50 times out of 51.** The other 2
incidents became low-priority notes, so none was dropped.

Phase 4 left two problems: 6 false alarms on 30 quiet times, and Gemini saying "high" confidence
on all 60 reports although 10 were wrong.

## What changed

1. **Confidence is calculated, not asked for.** Code compares Gemini's answer with two witnesses:
   does the most similar past incident tell the same story, and how often did these errors come
   with an incident before? Both agree: high. One: medium. None: low.
2. **"Needs a look".** A doubtful report no longer rings, and it is not thrown away either. It
   becomes a low-priority note.
3. **A second look.** When Gemini and the similarity search disagree, Gemini must argue against
   its own answer before it decides.

Everything was chosen on 54 practice moments from the earlier months, then frozen before the test.

## Practice: one fix at a time

18 incidents and 36 quiet times, 28 of them with unusual errors to tempt a false alarm.

| Version | Gemini's false alarms | False alarms after the calculated check |
| --- | --- | --- |
| Before | 4 | 1 |
| + error history shown to Gemini | **7** | 1 |
| + error history + second look | 2 | 1 |
| **+ second look (chosen)** | **2** | **1** |

The error history made Gemini more nervous, not wiser. The same numbers work well inside the
calculated check. An LLM is better at explaining than at weighing numbers.

## Final test: 60 new moments, once

![Final test](phase-4b/final_test.png)

| | Without Gemini | Gemini before | **Gemini now** | Goal |
| --- | --- | --- | --- | --- |
| False alarms, of 30 quiet times | 1 | 3 | **1** | at most 1 |
| Incidents that rang an alarm, of 30 | 24 | 30 | **28** | at least 27 |
| Low-priority notes: on incidents, on quiet times | 4, 2 | none | **2, 2** | |
| Incidents dropped silently | 2 | 0 | **0** | |
| Reports with the right type, or rightly quiet, of 60 | 53 | 55 | **58** | |
| "High" confidence that was right | 50 of 53 | not used | **50 of 51 (98%)** | at least 90% |

## What to keep in mind

- **Gemini is not fully repeatable.** Asked again without saved answers, it changed its mind on 2
  of 8 difficult practice cases. Small gaps, such as 3 false alarms against 1, are partly luck.
- **30 quiet times is a small test.** With 1 false alarm in 30, the true rate could be anywhere
  from about 0% to 17%.
- **The remaining false alarm fooled everyone.** On 2 December, a timeout message that had often
  come with network incidents appeared, and nothing followed. The similarity search and the error
  history agreed with Gemini, so it even got "high" confidence.
- **The test is about moments, not days.** Half of them are incidents, far more than in real life.
- **Gemini's value is now clear:** 28 against 24 incidents rung, none dropped, and a readable
  explanation. The no-Gemini version silently dropped 2.

## Decisions

1. The second look and the calculated check are on. The error history is not shown to Gemini.
2. Gemini's own confidence is gone from the code.
3. Test round 3 is now used up. Any later change needs new cases.

Further reading: [Google: Overfitting](https://developers.google.com/machine-learning/crash-course/overfitting/overfitting),
the reason for testing on cases nobody has read.
