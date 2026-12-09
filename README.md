# Fraud Decision Service

A fraud decision service that takes an ML model to production: versioned scoring, policy-based approve/review/decline decisions, an auditable decision log, and safe model rollout.

Reading version (zh-TW): [README.zh-TW.md](README.zh-TW.md)

> **Status:** runnable MVP. One Python decision service serves a LightGBM model behind an approve / review / decline API ([ADR-005](docs/decisions/ADR-005-portfolio-mvp-python-service.md)) and publishes every decision to Kafka through a transactional outbox and Debezium ([ADR-006](docs/decisions/ADR-006-outbox-cdc-postgres.md)); the model work behind it (phase 1) is complete with reports. A shadow consumer scores every decision with a second model off the request path and stores the comparison. Authentication, a schema registry, and the Java decision service are later phases.

## Quick start (no dataset needed)

Requirements: Docker with Compose, about 1.5 GB of free memory for the containers.

```bash
docker compose up --build -d --wait
scripts/demo.sh
scripts/events-e2e.sh   # kill test for decision events (about a minute)
scripts/shadow-latency.sh   # request latency with and without shadow scoring
docker compose exec shadow python -m fraud_service.shadow_report
docker compose exec shadow python -m fraud_service.shadow_report --json
```

The image trains a small **demo model on synthetic rows** at build time, because the IEEE-CIS data and models trained on it may not be redistributed. `/health` checks database connectivity (returning 503 if unavailable) and reports `"model_kind": "demo"`. To serve the real model, download the data (below), run `make -C ml serve-model`, then `docker compose -f compose.yaml -f compose.real.yaml up` (add `--profile real-shadow` with `SHADOW_BUNDLE_HOST_DIR` pointing to a second real bundle built without `--report-dir` to run shadow scoring against real traffic).

Example:

```bash
curl -s localhost:8000/v1/decisions -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: order-42' \
  -d '{"transaction_id": 42, "timestamp_seconds": 90000, "amount": "950.00",
       "fields": {"ProductCD": "C", "DeviceType": "mobile", "D1": 1}}'
```

```json
{"decision_id": "…", "transaction_id": 42, "outcome": "decline",
 "reason": "score_at_or_above_decline_threshold", "score": 0.90,
 "model_version": "demo-…", "policy_version": "thresholds-base-review0.02-…"}
```

## What the service does

```text
client ─HTTP─> FastAPI decision service
                 ├ validate: decimal-string amount, known raw fields only (422 otherwise)
                 ├ idempotency: same key + same body → stored decision; different body → 409
                 ├ score: fraud_ml features + preprocessing (same code as training) → LightGBM
                 ├ policy: versioned score thresholds fitted on validation (decision evaluation)
                 ├ failure rule: model error, timeout, or invalid score → review, never approve
                 └ one Postgres transaction: decision log row + outbox row
                      (request hash, model and policy versions, outcome, latency)
Postgres WAL ─> Debezium outbox router (Kafka Connect) ─> Kafka `fraud.decision-events`
                                                              ├ consumer: outcome counts per model,
                                                              │ deduplicated by event_id
                                                              └ shadow consumer: scores the request with a
                                                                second model, stores the comparison
```

Validation-error (422) responses carry `detail` entries containing only `type`, `loc`, and `msg`.

- Failure handling follows [ADR-003](docs/decisions/ADR-003-failure-routes-to-review.md) and is tested for errors, timeouts, and NaN or out-of-range scores.
- Concurrent requests with one `Idempotency-Key` store exactly one decision and one event (database constraint, tested).
- Events follow a versioned JSON Schema ([decision-made v1](docs/contracts/events/decision-made.v1.schema.json)); the service never calls Kafka, so publishing cannot slow or change a decision. With Kafka Connect stopped and the service killed after 200 commits, all events arrived once restarted, none lost or invented, and replaying the whole topic to the consumer changed no counts ([reliability report](docs/operations/reliability-report.md)).
- The served model has no per-card history features (no online feature store yet). Earlier measurement, from the m5-client run and not yet repeated for the current m6 features: on the test range it scored PR-AUC 0.583 against 0.580 for the full m5-client model, single seed ([serving report](ml/reports/serving/serving.md), code `aa4f024`; [evaluation](ml/reports/runs/m5-client/evaluation.md)). Current m6 results are in [m6-first-place](ml/reports/runs/m6-first-place/evaluation.md).
- Shadow scoring (S-7) never touches the request path: with the shadow consumer running, the median request-latency change over 5 alternating pairs of 200 sequential requests on a laptop was +0.61 ms at p50 and +8.58 ms at p99 (tolerance 10 ms; the p99 rise is CPU contention on one host), and shadow failures are stored with their cause instead of affecting decisions ([plan](docs/plans/shadow.md), [reliability report](docs/operations/reliability-report.md)).
- CI ([workflow](.github/workflows/ci.yml)) runs lint and tests for `ml/` and `service/` (with a Postgres container), builds the stack, and runs the demo and kill-test scripts.

| Path | Content |
|---|---|
| `ml/` | Pipeline: data checks, time split, features, training, evaluation, decision analysis, serving bundle |
| `service/` | FastAPI decision service, Kafka consumer, and their tests |
| `deploy/connect/` | Debezium outbox connector configuration and registration |
| `docs/` | Scope, decisions (ADRs), dataset card, model card, plans |

## Run the model pipeline (phase 1)

Requirements: [uv](https://docs.astral.sh/uv/) (it installs the pinned Python 3.14 and libraries from `ml/uv.lock`), about 16 GB RAM, and the IEEE-CIS data. The data is not in this repository: accept the competition rules on Kaggle, then either run `make fetch` with your own Kaggle API token or place `train_transaction.csv` and `train_identity.csv` in `data/raw/`.

From `ml/`:

| Command | Stage | Writes |
|---|---|---|
| `make setup` | Create the environment from the lock file (includes XGBoost and CatBoost) | `ml/.venv` |
| `make check` | Lint and unit tests (synthetic data only) | — |
| `make prepare` | Validate, add time-safe features, split by time, fit preprocessing on train | `data/processed/` + manifest |
| `make train` | Logistic regression, LightGBM, MLP, and XGBoost and CatBoost when enabled | `data/models/` + manifest (local only) |
| `make evaluate RUN=<name>` | Validation and test metrics | `ml/reports/runs/<name>/` |
| `make compare` | Table of all runs | `ml/reports/comparison.md` |
| `make tune` | Validation-only grid and seed-noise study | `ml/reports/tuning/` |
| `make consistency` | Time-consistency check of single features, training range only | `ml/reports/consistency/` |
| `make eda` | Exploratory data analysis: volume, fraud rate, missing values, amounts, client label purity (aggregates only) | `ml/reports/eda/` |
| `make explain` | SHAP (built into LightGBM) and gain importance by feature and family, validation sample | `ml/reports/explain/` |
| `make ablation` | Runs `m6a`-`m6c`, one 1st-place step each, then compare (slow) | `ml/reports/runs/m6*/` |
| `make fuse` | Offline fusion ablation | `ml/reports/fusion/` |
| `make decide` | Approve / review / decline policies and their cost | `ml/reports/decision/` |
| `make errors` | Error analysis by segment | `ml/reports/errors/` |
| `make figures` | Presentation figures from the reports | `ml/reports/figures/` |
| `make serve-model` | Serving bundle for the service (history features off; passes `--report-dir reports/serving`; `fraud_ml.bundle` also accepts `--seed`, `--review-capacity`, `--scenario`) | `data/serving/` (local only) + `ml/reports/serving/` |
| `make all` | Everything above except `tune`, from download to figures | all of the above |

Every stage refuses inputs whose manifest does not match the current `ml/params.yaml`. What each parameter does: [tuning guide](docs/ml/tuning-guide.md).

## Planned architecture (later phases)

```text
Transaction request
  -> Java decision service (Spring Boot; the MVP uses Python, ADR-005)
       -> sync HTTP -> Python inference service (active / canary model)
       -> Redis online features
       -> PostgreSQL: decision log + outbox (one transaction)      [done in the MVP]
            -> Debezium CDC -> Kafka `fraud.decision-events`       [done in the MVP]
                 -> shadow-scoring consumer -> inference service (shadow model)
Offline training and evaluation (Python, LightGBM) -> MLflow model registry
OpenTelemetry -> Prometheus / Grafana
```

Decisions are synchronous; Kafka carries events that must not add request latency. See [scope](docs/product/scope.md) for phases and acceptance criteria.

## Data

Uses the IEEE-CIS Fraud Detection dataset from Kaggle, replayed as simulated traffic. Raw data is not stored in this repository. See the [dataset card](docs/data/dataset-card.md) for terms, time semantics, and limitations.

## Boundaries

- Simulated decisions only. No real payments, banks, or customer data.
- Fraud scoring, not AML or KYC compliance.
- Performance figures, when published, are lab measurements on stated hardware.

## Results (phase 1)

Test range, 88,581 transactions after the training and validation periods; single seed; hardware (Apple M5 Pro, 18 CPUs, 48 GB), versions, and settings are in each report. Current pipeline: run `m6-first-place` ([evaluation](ml/reports/runs/m6-first-place/evaluation.md)).

- LightGBM test PR-AUC 0.565 and XGBoost 0.573, against 0.407 for logistic regression and 0.427 for an MLP ([comparison](ml/reports/comparison.md)).
- Following more of the IEEE-CIS 1st-place solution, rebuilt to use only past transactions ([mapping](docs/ml/first-place-adaptation.md)), did **not** improve on the earlier run `m5-client` (LightGBM validation PR-AUC 0.670 vs 0.676, test 0.565 vs 0.580); each ablation step moved validation PR-AUC by about one seed standard deviation ([ablation](docs/ml/first-place-adaptation.md#results-on-the-real-data)).
- New cards are the hard part: test PR-AUC 0.740 on transactions whose card was seen in training, 0.361 on new cards (LightGBM).
- Turning scores into decisions: a policy using calibrated probability × amount costs $2,073 per 1,000 transactions at a 2% review capacity, against $5,301 for approving everything and $2,719 for LightGBM score thresholds, under assumed costs (saving $646, 95% interval $476–$851); it is cheapest in all twelve combinations of three cost scenarios and four capacities ([decision report](ml/reports/decision/decision.md)).
- Negative results are reported too: fusing LightGBM with the MLP did not pass the rule fixed before the run ([fusion report](ml/reports/fusion/fusion.md)).
- Limits, drift, and intended use: [model card](docs/ml/model-card.md).

## Documentation

Start at [docs/INDEX.md](docs/INDEX.md).
