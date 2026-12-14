# Phase 0 results: loading the samples

Both 2,000-line samples download, parse and pass every quality check. Run:
`make ingest-sample`. Each run is logged in MLflow under the experiment `phase-0-ingest`.

| Check | BGL sample | HDFS sample |
| --- | --- | --- |
| Lines | 2,000 | 2,000 |
| Failed to parse | 0 (0%) | 0 (0%) |
| Missing timestamps | 0 | 0 |
| Duplicate lines | 0 | 0 |
| Out-of-order lines | 0 | 0 |
| Time covered | 5,128 hours (Jun 2005 to Jan 2006) | 37.7 hours |
| Alert lines | 143 (7.15%) | no line labels |

## What the samples tell us

1. **Severity is not the same as an incident.** BGL has 347 FATAL lines but only 143
   alert lines. A rule like "alert on every FATAL" would raise many false alarms. This is
   exactly why we need the rule baseline in Phase 2: to measure how bad the obvious rule is.
2. **The samples are scattered, not continuous.** 2,000 BGL lines spread over 214 days,
   from 1,778 different nodes. Time windows built on the sample would be almost empty, so
   correlation and prediction must use the full file.
3. **HDFS sessions cannot be rebuilt from the sample.** 2,000 lines mention 2,200
   different blocks, so most blocks show up only once. Block-level detection needs the full
   file and its `anomaly_label.csv`.
4. **Alert types are lopsided.** In the BGL sample, KERNDTLB (60) and KERNSTOR (30) make up
   63% of alerts. Rare alert types will be hard to predict.

## Not yet tested

The full downloads (`--size full`) are written but not run yet. They are 709 MB (BGL) and
1.5 GB (HDFS) and come first in Phase 1.
