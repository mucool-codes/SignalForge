"""Every pipeline or model run is logged in MLflow: a local SQLite database (mlflow.db)
for runs and metrics, and mlruns/ for artifacts such as charts and models."""

import os
import subprocess

import mlflow

from signalforge.config import ROOT

# No usage data leaves this machine, and no hints in the console.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def start_run(experiment: str, run_name: str):
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)
    run = mlflow.start_run(run_name=run_name)
    mlflow.set_tag("git_commit", git_commit())
    return run
