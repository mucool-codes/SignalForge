.PHONY: setup serve monitor ingest-sample phase-1 phase-2 phase-3 phase-3b phase-4 notebooks lint test mlflow

setup:          ## install everything into .venv
	uv sync

ingest-sample:  ## download the 2,000-line samples, parse them, run quality checks
	uv run signalforge ingest --dataset all --size sample

phase-1:        ## full files: download, parse, templates, HDFS block labels
	uv run signalforge ingest --dataset all --size full
	uv run signalforge templates --dataset all --size full

phase-2:        ## HDFS detection ladder and BGL early-warning signals (needs phase-1)
	uv run signalforge detect-hdfs
	uv run signalforge correlate-bgl

phase-3:        ## BGL forecast ladder, deep models, then the one-time test score
	uv run signalforge predict-bgl
	uv run --extra deep signalforge deep-bgl --model lstm
	uv run --extra deep signalforge deep-bgl --model lora
	uv run signalforge score-test-bgl

phase-3b:       ## fixes for Phase 3: seeds, stricter limits, chip watch list (LoRA takes hours on a CPU)
	uv run --extra deep signalforge repeat-deep --model lstm
	uv run --extra deep signalforge repeat-deep --model lora
	uv run signalforge alarm-margin
	uv run signalforge watch-chips --split validation
	uv run signalforge second-look
	uv run signalforge watch-chips --split test

phase-4:        ## test the agents on known cases (needs phase-3 and GOOGLE_API_KEY in .env)
	uv run signalforge evaluate-agents --split test

serve:          ## the live dashboard at http://localhost:8000 (builds missing data first)
	uv run signalforge prepare
	uv run signalforge serve

monitor:        ## Phase 5: weekly drift, and monthly retraining compared
	uv run signalforge monitor --charts

notebooks:      ## re-run the exploration notebooks and refresh the report charts
	cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace *.ipynb

lint:
	uv run ruff check . && uv run ruff format --check .

test:
	uv run pytest -q

mlflow:         ## open the experiment tracker at http://127.0.0.1:5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
