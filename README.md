# SignalForge

Multi-agent system that analyses system logs and predicts incidents before they happen.
The full plan lives in [docs/plan.md](docs/plan.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/).

```
make setup            # install dependencies into .venv
make ingest-sample    # download the 2,000-line BGL and HDFS samples, parse, check quality
make phase-1          # full datasets: download (~250 MB), parse 16M lines, mine templates
make phase-2          # HDFS detection models and BGL early-warning signals
make phase-3          # forecasting models (needs `uv sync --extra deep` for the LSTM and LoRA)
make phase-3b         # repeated seeds, stricter limits, chip watch list (hours on a CPU)
make phase-4          # test the agents on known cases (needs a Gemini key, see .env.example)
make notebooks        # re-run the exploration notebooks
make test             # run the tests
make mlflow           # open the experiment tracker at http://127.0.0.1:5000
```

Ask the agents about one moment, then approve or reject their report:

```
uv run signalforge investigate --at "2005-10-13 10:10"
uv run signalforge approve --run <id> --decision yes
```

Results so far: [Phase 0 report](docs/reports/phase-0.md), [Phase 1 report](docs/reports/phase-1.md), [Phase 2 report](docs/reports/phase-2.md), [Phase 3 report](docs/reports/phase-3.md), [Phase 3b report](docs/reports/phase-3b.md), [Phase 4 report](docs/reports/phase-4.md), [Phase 4b report](docs/reports/phase-4b.md).
