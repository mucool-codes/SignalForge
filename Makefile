.PHONY: setup ingest-sample lint test mlflow

setup:          ## install everything into .venv
	uv sync

ingest-sample:  ## download the 2,000-line samples, parse them, run quality checks
	uv run signalforge ingest --dataset all --size sample

lint:
	uv run ruff check . && uv run ruff format --check .

test:
	uv run pytest -q

mlflow:         ## open the experiment tracker at http://127.0.0.1:5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
