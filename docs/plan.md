# SignalForge plan

The full plan, with the architecture diagram, tech stack, pipeline, ML plan,
agent design and roadmap, lives in a Claude Doc:
https://claude.ai/artifact/Y2qvzW4H8ee4DBAf2PPiJp

## Roadmap at a glance

0. **Foundation:** repo, environment, CI, download script, journal, mistake log.
1. **Explore and parse:** bronze and silver layers for BGL and HDFS, data quality checks, exploration.
2. **Detect and correlate:** HDFS anomaly detection, BGL precursor pattern mining.
3. **Predict, tune, fine-tune:** BGL "alert in the next N minutes" models, Optuna, SHAP, LoRA experiment.
4. **Agents:** LangGraph Supervisor, Parser, Analyst, Correlation, Predictor, Investigator, Reporter. LLM: Gemini, set in `configs/agents.yaml`.
5. **Serve and monitor (stretch):** FastAPI, live replay, our own dashboard page, Docker, drift, monthly retraining.
