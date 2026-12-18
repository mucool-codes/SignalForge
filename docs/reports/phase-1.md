# Phase 1 results: parsing and exploring the full datasets

Both full files are parsed, turned into templates and explored. Run `make phase-1`
(downloads about 250 MB, then parses 16M lines in under a minute). Charts are made by
`notebooks/01_bgl_explore.ipynb` and `notebooks/02_hdfs_explore.ipynb`.

## Parsing at full scale

| | BGL | HDFS |
| --- | --- | --- |
| Lines | 4,747,963 | 11,175,629 |
| Failed to parse | 10 (corrupted lines, saved) | 0 |
| Templates found by Drain3 | 421 | 47 |
| Grouping accuracy vs loghub hand labels (2k sample) | 97.0% | 100% |
| Labels | 348,460 alert lines (7.34%) | 16,838 of 575,061 blocks anomalous (2.93%) |

**A bug that "passed".** The first full BGL run reported 0 parse failures, yet 306 lines
were wrong: when the node is unknown it is written as `-` and one field is missing, so
every column after it shifted. A level of `Kill` gave it away. The parser now handles
these lines, and 10 truly corrupted lines (two writes mixed together) are saved as
failures. Lesson: a check that passes only says what it checks.

**Why HDFS has 47 templates, not loghub's 29.** Drain3 splits exception messages by
exception type (`Connection reset by peer` vs `Broken pipe`), which loghub merges. That is
more detail, not an error, and it may help detection.

## BGL: when, where, what comes before

![Alerts per day](phase-1/bgl_alerts_per_day.png)

- **Alerts come in bursts.** Only 665 of 3,618 hours have any alert. The busiest 10 hours
  hold 62% of all alert lines, and the busiest 100 hours hold 89%.

![Gaps between alerts](phase-1/bgl_alert_gaps.png)

- **99.2% of alerts follow another alert within 1 second.** One incident writes thousands
  of alert lines. Grouping alerts into **episodes** (a new one after 30 quiet minutes)
  turns 348,460 alert lines into **614 episodes**. Phase 3 will predict episodes.

![Alerts by rack](phase-1/bgl_alert_racks.png)

- **One rack on one day dominates.** Rack R30 on 11 June 2005 wrote 152,183 alert lines,
  44% of the whole dataset. That is also why the first 10% of the file had a 41% alert
  rate: a slice from the start is not a fair sample.

![Alert types](phase-1/bgl_alert_types.png)

- **Three alert types make up 78% of alert lines:** KERNDTLB (45%), KERNSTOR (19%) and
  APPSEV (15%).
- **The template almost decides the label.** 46 templates are always alerts, 366 are never
  alerts and only 9 are mixed. So spotting an alert *as it happens* is nearly trivial on
  BGL. If a model scores very high on that task, it is no sign of skill. The real
  challenge is predicting the next episode **before** its first alert line.
- **Possible early warnings (first look).** Some normal templates appear *only* in the
  hour before an episode, such as `MACHINE CHECK ...` (14,482 lines), `Found invalid node
  ecid in processor card slot ...` and `rts tree/torus link training failed ...`. Phase 2
  tests whether they truly come first or are just part of the same incident.

## HDFS: how failing blocks differ

![Block lengths](phase-1/hdfs_block_lengths.png)

- **2.93% of blocks are anomalous.**
- **37% of anomalous blocks stop after 5 lines or fewer; no normal block does.** 72% of
  normal blocks have 13 to 19 lines.
- **32 templates appear only in anomalous blocks.** The strongest:
  `writeBlock ... received exception java.io.IOException: Could not read from stream`
  shows up in 19% of anomalous blocks and in no normal block. `Unexpected error trying
  to delete block ... BlockInfo not found` shows up in 30% of anomalous blocks and in
  0.04% of normal ones.

## Your guesses vs what happened

| Question | Your guess | Result |
| --- | --- | --- |
| Templates in BGL | about 50 | **421** (but 46 are always alerts, and half of them have under 70 lines) |
| Share of HDFS blocks anomalous | 7% | **2.93%** |
| Alerts even or in bursts? | bursts | **Bursts, strongly:** 10 hours hold 62% of alert lines |

## Decisions for Phase 2 and 3

1. Measure BGL prediction on **episodes** (614), not alert lines.
2. Split BGL by time, and make sure 11 June 2005 does not decide the score on its own.
3. Never use the current line's template as a feature for "alert now": it gives the
   answer away. Prediction features use only lines from before the window.
4. A starting point for windows: look back 60 minutes, predict the next 10 to 30 minutes.
   Phase 3 tunes both.
