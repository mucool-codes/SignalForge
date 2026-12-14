# Mistake log

Every bug, bad assumption, leaked label or overfit model gets a row. Newest first.

| Date | What went wrong | How we noticed | Root cause | Lesson / rule added |
| --- | --- | --- | --- | --- |
| 2026-12-14 | MLflow refused to start with a `./mlruns` folder | Crash on the first run | New MLflow versions retired the plain-folder backend | Use `sqlite:///mlflow.db` for MLflow tracking |
| 2026-12-14 | Quality checks crashed calling `fetchone()` on a DuckDB query | Crash on the first run | DuckDB changed its API; code was written from memory of an older version | Run code end to end on the sample before calling a step done |
