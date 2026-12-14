# SignalForge

Multi-agent system that analyses system logs and predicts incidents before they happen.
The full plan lives in [docs/plan.md](docs/plan.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/).

```
make setup            # install dependencies into .venv
make ingest-sample    # download the 2,000-line BGL and HDFS samples, parse, check quality
make test             # run the tests
make mlflow           # open the experiment tracker at http://127.0.0.1:5000
```

Results so far: [Phase 0 report](docs/reports/phase-0.md).
