# Phase 1: Explore and parse

**Concepts:** data bigger than memory (lazy queries, streaming to Parquet), log parsing
with Drain3, measuring a parser with grouping accuracy, data profiling, joins, time-series
basics (rates, bursts, gaps), and episodes.

**My guesses:** BGL has about 50 templates; 7% of HDFS blocks are anomalous; BGL alerts
come in bursts.

**What happened:** 421 templates; 2.93% anomalous blocks; bursts confirmed, and stronger
than expected (99% of alerts within 1 second of the previous one, 44% of all alert lines
from one rack on one day).

**What surprised me:** the BGL label is almost decided by the template, so "detect the
alert as it happens" is easy and "predict it before" is the real problem.

**What I would do differently:** look at the values in every column after parsing, not
just the failure count. A parse that "passes" can still be wrong.
