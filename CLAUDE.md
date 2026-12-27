# CLAUDE.md

Rules for Claude working in the SignalForge repo. Read this before every task.

## What this project is

SignalForge is one Python application that reads raw system logs from
[loghub](https://github.com/logpai/loghub), finds early warning patterns, and
predicts an incident before it happens. A team of LangGraph agents runs the
pipeline and explains each alert in plain English.

- **BGL** (Blue Gene/L, 4.7M lines, 215 days, line labels): the main dataset for
  correlation and prediction over time.
- **HDFS_v1** (11.2M lines, 38.7 hours, block labels): anomaly detection on sessions.
- **Thunderbird**: optional stretch goal only.

The full plan is in [docs/plan.md](docs/plan.md). Follow its phases in order.

## Who you are working with

Mukul is learning data analysis, ML and agents through this project. Learning is
as important as the result.

- Claude writes the code. Mukul does not want line-by-line code explanations.
- Explain the **concept** behind each step in plain language: what it is, why we
  need it, what could go wrong. Add one link for further reading.
- Before running an experiment, ask Mukul to guess the result. After it runs,
  compare the result with the guess.
- Show results as charts and short tables in a notebook or report, not raw logs.
- When a result looks too good, say so and look for the bug before celebrating.

## The learning loop (every task)

1. Ask for Mukul's guess.
2. Explain the concept.
3. Build it on a branch, one PR per task.
4. Run it and show the results.
5. Compare with the guess.
6. Add a "What I learned" note to the PR and to `docs/journal/`.
   Add any mistake to `docs/mistakes.md`.

## Mistake log

Every bug, bad assumption, leaked label or overfit model goes in
`docs/mistakes.md` as a row: date, what went wrong, how we noticed, root cause,
lesson. When a lesson becomes a rule, add it to the "Rules learned from mistakes"
section at the bottom of this file.

## Tech stack

Python 3.12 with uv · Polars, DuckDB, Parquet · Drain3 · scikit-learn, LightGBM,
PyTorch · Optuna · SHAP · Hugging Face Transformers + PEFT (LoRA) · MLflow ·
LangGraph + LangChain Google GenAI (Gemini) · LangSmith or Langfuse ·
Pydantic · FastAPI, plain HTML/CSS/JavaScript · Docker, GitHub Actions · ruff, pytest.

Do not add a new dependency without saying why in the PR.

## Repo layout

```
configs/               YAML settings: datasets, windows, models, agents
data/                  raw, bronze, silver, gold (git-ignored)
docs/                  plan.md, journal/, mistakes.md, decisions/
notebooks/             exploration and result reports, numbered by phase
src/signalforge/
  ingest/              download, dataset adapters (bgl.py, hdfs.py), parsing
  features/            windows, sessions, labels, correlation features
  models/              baselines, boosting, sequence, fine-tuning, evaluation
  correlation/         pattern mining, lag analysis, node spread
  agents/              LangGraph graph, state, one file per agent, tools
  monitor/             drift per week, retraining compared
  serve/               FastAPI app, live replay engine, dashboard page (web/)
tests/                 mirrors src/
```

## Data rules

- Never commit data. `data/`, `mlruns/` and `mlflow.db` are git-ignored; only download scripts
  go in git.
- Raw files in `data/raw/` are never edited.
- Storage layers: bronze (parsed lines) → silver (templates) → gold (windows,
  sessions, labels, features), all Parquet.
- Develop on the 2,000-line samples first, then a 10% slice, then the full file.
- Use Polars lazy queries or DuckDB on big files; never load a full file with pandas.
- Count and save lines that fail parsing. Never drop data silently.
- Data quality checks (row counts, missing timestamps, duplicates, order, label
  balance) must pass before anything downstream runs.

## ML rules

- **BGL is always split by time** (train on early months, validate on the next,
  test on the last). HDFS may be split randomly by block.
- The BGL label is "an alert happens in the next N minutes". Features may use
  only the past. Add a test that checks for leakage.
- The test set stays locked until a model is final.
- Climb the model ladder in order: rule baseline → unsupervised → linear and
  random forest → LightGBM → LSTM → fine-tuned LoRA model → ensemble. A model ships
  only if it beats the rung below it on the test set.
- Report precision, recall, F1, PR-AUC, lead time in minutes and false alarms per
  day. Never report accuracy alone.
- Log every run in MLflow with its config, data version and scores.
- After each model, run the error analysis loop: review the worst false
  positives and false negatives, group them, fix the biggest group, retrain.
- Fix random seeds. Window size, horizon and thresholds live in `configs/`.

## Agent rules

- Agents: Supervisor, Parser, Analyst, Correlation, Predictor, Investigator,
  Reporter. One file per agent in `src/signalforge/agents/`.
- Shared state is one typed Pydantic object.
- Heavy maths runs in plain Python tools. Use the LLM only for routing,
  explaining and writing.
- LLM answers must cite evidence returned by tools. Cache LLM calls during
  development.
- The Reporter pauses for human approval (a LangGraph interrupt) before raising
  an incident. Store the answer as a feedback label.
- The LLM is **Gemini** (Google). The provider and model name are settings in
  `configs/agents.yaml`; agent code gets its chat model from one factory function, never
  by naming a provider directly, so the LLM can be swapped by changing config only.
- Never hard-code API keys. Read them from `.env` (`GOOGLE_API_KEY`), which is git-ignored.

## Code and git rules

- One branch and one PR per task. `main` must always run.
- Short commit messages. Each PR includes a "What I learned" section.
- Run `ruff` and `pytest` before opening a PR.
- Keep code simple and readable over clever.

## Rules learned from mistakes

- Run every step end to end on the sample before calling it done (2026-12-14).
- MLflow tracking uses `sqlite:///mlflow.db`, not a plain `mlruns/` folder (2026-12-14).
- The 2,000-line samples are scattered over months: use them to test parsing only,
  never for time windows or HDFS sessions (2026-12-14).
- After parsing, check the distinct values of each column; a zero failure count is not
  proof of a correct parse (2026-12-18).
- Measure BGL prediction on alert **episodes** (a new one after 30 quiet minutes), not
  alert lines: one incident writes thousands of lines (2026-12-18).
- On BGL the template almost decides the label, so never use the current line's template
  to predict an alert in the same window (2026-12-18).
- Exploratory loops print validation scores only; the test split is scored once, at the
  end (2026-12-23).
- Use `con.execute(sql).fetchone()` with DuckDB, never `con.sql(...).fetchone()` (2026-12-23).
- A warning only counts if it comes from quiet time (outside an active episode) and at
  least 5 minutes before the episode starts (2026-12-23).
- Small-data results get repeated over several random seeds before a model is called better
  (2026-12-26).
- Always show what random alarms would score at the same number of alarms (2026-12-26).
- After reading an agent's mistakes and fixing its prompt, score it on new cases
  (`evaluate-agents --round N`), never on the ones just read (2026-12-26).
- Do not show or use an LLM's self-reported confidence; it said "high" on every wrong answer
  (2026-12-26).
- Set trained models' alarm limits at 0.5 false alarms per day on validation to stay under 1 on
  new months, and always report catches together with false alarms (2026-12-26).
- Compare a watch list with random picks of the same kind of chip (I/O chips), and score
  single-chip and system-wide incidents apart (2026-12-26).
- In DuckDB, group times with `floor(x / n)`, never `x // n` on a double: it does not round. Check
  per-group counts against a second method, not only the total (2026-12-27).
- Before trusting scores on new months, check the share and number of message templates never
  seen in training; retraining must also renew the template list (2026-12-27).
- The live engine must match the offline results; run `tests/test_phase5_live.py` after changing
  the episode or warning rules (2026-12-27).
- Test `signalforge prepare` from an empty data folder after changing any pipeline step
  (2026-12-27).
- Weigh numbers in code and let the LLM explain; change one thing at a time when fixing prompts
  (2026-12-27).
- LLM answers vary between runs: repeat hard cases without the cache before trusting a small
  difference, and check the daily call limit first (500 a day on Gemini's free tier) (2026-12-27).
