# Entry points for the ml/ component. Run from this directory.
# Every sync and run keeps the boosting extra (XGBoost, CatBoost): `uv sync`
# removes packages it is not asked for, so a stage syncing only its own extra
# (fetch, figures) would otherwise uninstall the models' libraries.
BOOSTING := --extra boosting
.PHONY: setup lint test check fetch prepare data train evaluate compare tune consistency eda explain ablation fuse decide errors figures all serve-model demo-model

setup:  ## Create the virtual environment from uv.lock (with XGBoost and CatBoost)
	uv sync --locked $(BOOSTING)

lint:  ## Lint and check formatting
	uv run $(BOOSTING) ruff check .
	uv run $(BOOSTING) ruff format --check .

test:  ## Run unit tests
	uv run $(BOOSTING) pytest

check: lint test  ## Everything CI would run

fetch:  ## Download the labeled IEEE-CIS tables (needs accepted rules and a Kaggle API token)
	uv sync --locked --extra fetch $(BOOSTING)
	uv run $(BOOSTING) python -m fraud_ml.fetch

prepare:  ## Validate, split by time, fit preprocessing on train, write artifacts + manifest
	uv run $(BOOSTING) python -m fraud_ml.prepare

data: fetch prepare  ## Raw download through processed artifacts

train:  ## Train baseline, LightGBM, MLP (+ XGBoost, CatBoost if enabled) from prepared artifacts
	uv run $(BOOSTING) python -m fraud_ml.train

RUN ?= latest
evaluate:  ## Score validation and test ranges into reports/runs/$(RUN); e.g. make evaluate RUN=m3-features
	uv run $(BOOSTING) python -m fraud_ml.evaluate --run $(RUN)

compare:  ## Tabulate all runs into reports/comparison.md
	uv run $(BOOSTING) python -m fraud_ml.compare

all: data eda train evaluate compare explain fuse decide errors figures  ## Reproduce everything from download to report

tune:  ## Validation-only LightGBM grid and seed-noise study into reports/tuning
	uv run $(BOOSTING) python -m fraud_ml.tune

eda:  ## Exploratory data analysis (aggregates only; label statistics on the training range) into reports/eda
	uv run $(BOOSTING) python -m fraud_ml.eda

explain:  ## SHAP and gain importance of LightGBM on a validation sample into reports/explain
	uv run $(BOOSTING) python -m fraud_ml.explain

ablation:  ## Runs m6a-m6c (one 1st-place step each) into reports/runs, then compare (slow: three full trainings)
	uv run $(BOOSTING) python -m fraud_ml.ablation

consistency:  ## Time-consistency check of single features on the training range into reports/consistency
	uv run $(BOOSTING) python -m fraud_ml.consistency

fuse:  ## Offline fusion ablation (fit on early validation, choose on late validation, report on test)
	uv run $(BOOSTING) python -m fraud_ml.fusion

decide:  ## Decision-level evaluation: thresholds fitted on validation, costs reported on test
	uv run $(BOOSTING) python -m fraud_ml.decide

figures:  ## Presentation figures from committed reports into reports/figures (no data needed)
	uv sync --locked --extra figures $(BOOSTING)
	uv run $(BOOSTING) python -m fraud_ml.figures

errors:  ## Error analysis: LightGBM misses and false alarms by segment on test
	uv run $(BOOSTING) python -m fraud_ml.errors

serve-model:  ## Serving bundle from the real data, history features off (local only; never commit)
	uv run $(BOOSTING) python -m fraud_ml.bundle --out ../data/serving --report-dir reports/serving

demo-model:  ## Serving bundle trained on synthetic rows, so the service runs without the dataset
	uv run $(BOOSTING) python -m fraud_ml.bundle --demo --out ../data/demo
