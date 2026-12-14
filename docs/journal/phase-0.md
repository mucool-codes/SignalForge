# Phase 0: Foundation

**Concept:** a reproducible setup. One command installs the same packages everywhere
(uv and its lockfile), settings live in `configs/`, raw data is never edited, and every
run is logged (MLflow) so results can be traced to the code and data that made them.

**Also learned:** bronze layer (raw lines split into columns and saved as Parquet),
data quality checks, and lazy reading so big files never sit in memory.

**My guess:** _(Mukul: how many of the 2,000 BGL lines are alerts?)_

**What happened:** 143 alerts (7.15%), and 347 FATAL lines. Severity and incidents are
different things. The samples are spread over months, so the real work needs full files.

**What I would do differently:** check library release notes before using a familiar API.
Two libraries had changed under us (see `docs/mistakes.md`).
