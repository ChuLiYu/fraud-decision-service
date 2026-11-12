# Plan: Phase 2, synchronous decision service

Status: draft, on hold until M4 is complete (owner decision D1, 2026-11-12). Implements scope [phase 2](../product/scope.md#phase-2--synchronous-decision-service-s-2-to-s-5-s-10) (S-2 to S-5, S-10). Nothing here changes scope; the start date conflicts with [ADR-004](../decisions/ADR-004-course-first-priority.md) (see decision D1).

## Goal

A caller sends one card-not-present transaction to the Java decision service and receives `approve`, `review`, or `decline`. The decision service calls the Python inference service for a score, applies a versioned policy, and records the decision so it can be explained and replayed. Any failure to get a valid score yields `review` ([ADR-003](../decisions/ADR-003-failure-routes-to-review.md)).

## Architecture

```text
caller ──HTTP──> decision service (Java, Spring Boot) ──HTTP──> inference service (Python, FastAPI)
                    │ validation, idempotency, policy,            │ shared preprocessing + LightGBM
                    │ resilience, decision log                     │ returns score + model version
                    └── PostgreSQL (decision log, idempotency keys)
```

Boundaries follow [ADR-002](../decisions/ADR-002-java-decision-python-inference.md): the inference service holds no decision logic; the decision service never touches model internals.

Repository layout (new top-level directories):

| Path | Owner | Content |
|---|---|---|
| `contracts/` | shared | OpenAPI documents; the source both services are tested against |
| `inference/` | Python | FastAPI service; depends on `ml/` (`fraud_ml`) as a path dependency so preprocessing is the same code as training |
| `decision/` | Java | Spring Boot service, Gradle wrapper, Flyway migrations |

## Key design choices

1. **Serving features.** The history features from M3a (`fe_*_prior_count` and others) need past transactions per card. Phase 2 has no online feature store (that is S-9, phase 4). The served model is therefore a *serving variant* trained with history features off (request-time features only); its metric gap to the full model is reported. Scoring a full model with history features missing would treat unknown values as known, which ADR-003 forbids.
2. **Model artifact.** The inference service loads the LightGBM text model and `preprocessor.json` from `data/models` and `data/processed` (never committed). The model version is the models-manifest hash, so every decision traces to one training run.
3. **Policy.** A versioned YAML file of score thresholds (`approve` below `t_review`, `decline` at or above `t_decline`, `review` between). The version is the file hash plus a name. Threshold values come from M4 decision-level evaluation; phase 2 ships placeholders marked as such.
4. **Idempotency.** `Idempotency-Key` header, unique in PostgreSQL with the request hash. Same key and same body returns the stored decision; same key with a different body returns 409. Concurrent duplicates are resolved by the unique constraint, not by in-memory locks.
5. **Resilience.** Per-call timeout, bounded retries on idempotent failures only, and a circuit breaker (Resilience4j). Any path without a valid score records `review` with cause `timeout`, `circuit_open`, `error`, or `invalid_response`.
6. **Money.** Amounts are decimal strings in the API and `NUMERIC` in the database, never binary floating point (scope constraint).
7. **Data rule.** Tests and fixtures use synthetic rows only. The parity check reads real rows from the local `data/` directory and writes only aggregate results (dataset rules 7A/7B).

## Slices

Each slice ends with a runnable, committed result and its own tests. Level for all slices is 中間 (API contract, database schema, or new dependencies): each needs the checks below, one context-free independent review, and owner approval before merging.

| # | Slice | Acceptance (observable) | Implementer | Depends on |
|---|---|---|---|---|
| 1 | OpenAPI contracts for scoring and decision APIs | `contracts/*.yaml` lint clean; examples cover approve, review (each degraded cause), decline, 409, 422 | Claude (design) | D1 |
| 2 | Serving variant of the model | `make train` with a serving params profile writes a model without history features; evaluation report shows its gap to the full model | Codex | 1 |
| 3 | Inference service scaffold | `inference/` with pinned FastAPI and uvicorn in `uv.lock`; health endpoint; lint and an empty test pass | Claude (needs network to lock) | 1 |
| 4 | Inference scoring endpoint | `POST /v1/score` validates against the contract, reuses `fraud_ml` preprocessing, returns score and model version; contract test against `contracts/`; refuses to start on a manifest mismatch | Codex | 2, 3 |
| 5 | Offline/online parity (S-10) | Script scores a fixed local sample offline and through the service; max absolute difference within a stated tolerance; report holds aggregates only | Codex | 4 |
| 6 | Decision service scaffold | `decision/` with Gradle wrapper, pinned Spring Boot and JDK, PostgreSQL via Testcontainers, Flyway baseline; `./gradlew test` passes | Claude (needs network; D2) | 1 |
| 7 | Decision core | Validation, policy evaluation, decision log (request hash, model version, policy version, score, outcome, latency); concurrent duplicates with one key produce exactly one decision (test) | Codex | 6 |
| 8 | Resilience and degraded paths | WireMock fault tests: inference down, slow, 5xx, malformed, circuit open; each yields `review` with the recorded cause; never `approve` without a valid score | Codex | 7 |
| 9 | End-to-end check | Docker Compose runs both services and PostgreSQL; one scripted request per outcome succeeds | Codex | 5, 8 |
| 10 | Service authentication (S-5) | Unauthenticated calls rejected | deferred (scope allows) | D3 |

CI (GitHub Actions running unit and Testcontainers tests) is left out of this plan: workflow files change the checking mechanism and need separate owner approval.

## Checks per slice

- Python: `make check` in `ml/` and the matching target in `inference/` (ruff, pytest).
- Java: `./gradlew check` (tests include Testcontainers; Docker must be running).
- Codex runs in a sandbox without network or installed dependencies, so it may not be able to run these. The coordinator reruns them outside the sandbox; Codex's own report does not count as passing.

## Decisions for the owner

| ID | Decision | Options and effect | Recommendation |
|---|---|---|---|
| D1 | Start phase 2 now, before the course submission | Yes: revise ADR-004's timing, shares time with M3b–M4. No: keep this plan as a draft until after submission | Decided 2026-11-12: finish M3b–M4 first; consistent with ADR-004, no ADR change |
| D2 | JDK for the decision service | Only JDK 18 (end of life) is installed. JDK 21 LTS (widest tool support; Temurin 21 supported to at least 2029) or JDK 25 LTS (newer; needs Gradle 9.1+, some tools still catching up) | Decided 2026-11-12: JDK 21 LTS, for stability and broad support; the owner installs it (for example Homebrew `temurin@21`); support dates rechecked at adoptium.net/support before install |
| D3 | Service authentication | Defer (scope allows) or include with Spring Authorization Server in a later slice | Defer until slices 1–9 pass |

## Risks

- **Course time.** Phase 2 work competes with M3b–M4, which carry the course grade.
- **Sandbox builds.** Gradle and uv need network; scaffolding stays with the coordinator so Codex works against a locked build.
- **Serving variant gap.** Without history features the served model is weaker; the gap is reported rather than hidden.
- **Version currency.** Exact versions (Spring Boot 4.0.x or 4.1, FastAPI, uvicorn) are checked against official release pages at scaffold time.
