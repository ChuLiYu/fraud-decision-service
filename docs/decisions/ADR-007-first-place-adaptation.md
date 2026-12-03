# ADR-007: Adapt the IEEE-CIS 1st-place solution under the time-safety rules

- Status: Accepted
- Date: 2026-12-02
- Decider: project team (request to improve the model following the 1st-place solution)
- Changes: extends S-1 (features, column selection) and S-18 (comparison models) in phase 1; no scope item added or removed

## Context

The model work so far took one idea from the IEEE-CIS 1st-place solution (the client key `card1 + addr1 + D1n`, run `m5-client`). The team asked to follow the rest of that solution. Most of it uses aggregates over all of a client's transactions, including later ones, and post-processes predictions with later transactions too. That contradicts leakage rule 2 of the [dataset card](../data/dataset-card.md) and the purpose of the project, a service that decides when a transaction arrives.

## Decision

- Adopt every technique that can be computed from the transaction and earlier transactions, rewritten as past-only: client means, client standard deviations, count encoding, amount per client and product, `D` normalization, `M` flags.
- Adopt column selection fitted on the training range only: `V` reduction by missing-value group and correlation, an explicit drop list (V322–V339 from the 1st-place time-consistency test), and a time-consistency report on the training range that suggests further drops without applying them.
- Add XGBoost and CatBoost as optional models next to LightGBM, and report their equal-weight mean. They are an optional dependency (`boosting` extra) so the service image does not grow.
- Report a past-only per-client score average next to each chosen model, and every model's quality on known versus new clients.
- Leave out look-ahead aggregates and look-ahead post-processing, and keep the single time split.
- The mapping, technique by technique, is in [first-place-adaptation.md](../ml/first-place-adaptation.md).

## Alternatives considered

- **Reproduce the solution exactly (full-history aggregates).** Higher offline scores, but they come from information a live decision does not have; the comparison with earlier runs and the decision-cost results would no longer hold.
- **Run look-ahead features as a labelled "upper bound" ablation.** Informative for the report, but it needs a second feature path and its own leakage exemptions; not done now, possible later.
- **Add only XGBoost and CatBoost.** Less work, but the 1st-place gain came mainly from client features, not from the model choice.

## Consequences

- `make all` takes longer: two more models (much faster with `device: cuda`) and the decision stage evaluates more score columns.
- `params.yaml` has new sections (`selection`, `xgboost`, `catboost`, `postprocess`, `consistency`); configurations without them keep the old behaviour, because each section defaults to off.
- Outcome (2026-12-02): on the real data the adapted techniques did not improve on `m5-client` (validation PR-AUC 0.670 vs 0.676); the pipeline keeps them because they are time-safe and documented, and the ablation is reported as a negative result ([results](../ml/first-place-adaptation.md#results-on-the-real-data)).
