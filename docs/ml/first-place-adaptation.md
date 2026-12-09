# Adapting the IEEE-CIS 1st-place solution

Status: run on the real data (`m6-first-place` and ablation `m6a`-`m6c`, 2026-12-02); results below.

Reading version (zh-TW): [first-place-adaptation.zh-TW.md](first-place-adaptation.zh-TW.md)

Sources: Chris Deotte, "1st Place Solution – Part 1" (Kaggle discussion 111284, 2019) and Konstantin Yakovlev and Chris Deotte, "1st Place Solution – Part 2" (Kaggle writeup, 2019). Decision record: [ADR-007](../decisions/ADR-007-first-place-adaptation.md).

## The idea in one paragraph

The labels mark a whole card as fraud once one chargeback is reported, so the 1st-place team predicted **fraudulent clients, not transactions**. A client (card) is approximated by `card1 + addr1 + D1n`, where `D1n = transaction day − D1` is the day the card was first seen. The key itself is never a feature, because most test clients are new; instead the model gets **aggregates over the key** (means, standard deviations, counts), which describe a client it has never seen. They also reduced the 339 `V` columns, checked each feature for **time consistency**, blended **CatBoost, LightGBM and XGBoost**, and finally **averaged predictions per client**.

## What this project does with each technique

The winners optimized a leaderboard and used every row, including later ones. This project is a decision service that scores each transaction when it arrives, so every feature must be computable from the transaction and **earlier** transactions only (dataset card, leakage rule 2). Each technique is therefore kept, adapted to past-only, or left out:

| 1st-place technique | Here | Where | Status |
|---|---|---|---|
| Client key `card1 + addr1 + D1n`, never used directly | Same key, never a feature | `features.client_key` | Kept (already in run `m5-client`) |
| Normalize `D` columns: `Dn = day − D` | `fe_<D>_start` for D1, D2, D3, D4, D5, D10, D11, D15 | `features.day_offsets` | Kept |
| Aggregates over the key: mean of C, M, D, V columns | Mean over the key's **earlier** transactions; includes `TransactionAmt`, M flags and the V columns the team named (V127, V136, V307, V309, V320) | `features.client_means`, `binary_flags` | Adapted to past-only |
| `groupby(uid).C14.std()`: 0 means one card, >0 means the key mixes cards | Standard deviation over earlier transactions of C1, C13, C14, amount, D10n, D15n | `features.client_stds` | Adapted to past-only |
| Distinct counts per key | Earlier distinct emails, devices, browsers | `features.client_nunique` | Kept |
| Frequency encoding of card, address, email, device | Count of **earlier** rows with the value | `features.count_keys` | Adapted to past-only |
| Amount normalized by client and product | Amount ÷ mean earlier amount of the same key and `ProductCD` | `features.group_keys` | Adapted to past-only |
| `V` reduction: group by missing-value structure, keep an uncorrelated subset | Same, fitted on the training range only; threshold 0.75 | `selection.v_reduce`, `ml/src/fraud_ml/select.py` | Kept (PCA and group-mean variants not implemented) |
| Drop V322–V339 (failed time consistency) | Same | `selection.drop_columns` | Kept |
| Time-consistency test: one feature, first month → last month | Same test inside the **training range only**; a report of candidates, a human decides | `make consistency`, `ml/src/fraud_ml/consistency.py` | Kept as a report |
| Models: CatBoost, LightGBM, XGBoost | All three; XGBoost settings after the 1st-place notebook | `xgboost`, `catboost` sections | Added |
| Final blend: equal-weight average (and a stack) | Equal-weight mean of the trained trees, `gbdt_mean`; nothing fitted | `evaluate.score_all` | Kept (the stack is covered by the existing fusion ablation) |
| Post-process: replace each prediction by the client's average prediction | Mean of this score and the **same key's earlier scores in the scored range**; reported as `<model>_pp` | `postprocess`, `ml/src/fraud_ml/postprocess.py` | Adapted to past-only |
| Validation: known vs unknown clients | Every model scored separately on transactions whose key was seen in the training range (`known`) and new ones | evaluation report, "Client segments" | Added |
| Multiple holdouts, month GroupKFold, adversarial validation, client-level holdout | — | — | Not done; the project keeps one time split (train / validation / test) so the test range is used once |
| Aggregates using later transactions; key-level PCA on V groups | — | — | Left out: look-ahead or not needed |

Two consequences are worth saying out loud:

1. **Past-only aggregates are weaker for a client's first transactions.** The winners' mean over all of a client's rows is already informative on the first row; here the first row of every client has no history. Results will therefore be below the leaderboard numbers (which also used a different metric, ROC-AUC on the competition test set, and are not comparable to this project's PR-AUC on its own test range).
2. **Post-processing uses scores, not labels, and never mixes in training-range scores.** Training scores are in-sample and would carry training labels into the average.

## Results on the real data

Run on an Apple M5 Pro (18 CPUs, 48 GB), single seed; reports: [comparison](../../ml/reports/comparison.md), [m6-first-place](../../ml/reports/runs/m6-first-place/evaluation.md), [EDA](../../ml/reports/eda/eda.md), [explanation](../../ml/reports/explain/explain.md). PR-AUC, LightGBM unless named:

| Run | Step | Validation | Test |
|---|---|---|---|
| `m5-client` | Before (client key only) | 0.676 | 0.580 |
| `m6a-features` | + past-only 1st-place features | 0.673 | 0.573 |
| `m6b-selection` | + V reduction and drop list | 0.670 | 0.565 |
| `m6c-models` | + XGBoost | 0.671 | 0.573 |
| | tree mean (LightGBM, XGBoost, CatBoost) | 0.664 | 0.567 |
| | tree mean + per-client averaging | 0.664 | 0.562 |

What this shows:

- **The winners' insight holds on this data:** of 62,024 client keys with two or more training transactions, 96.7% are always legitimate, 1.8% always fraud, and 1.5% mixed ([EDA](../../ml/reports/eda/eda.md)).
- **Rebuilt to look only backward, the techniques did not help.** Every step moved validation PR-AUC by about one seed standard deviation (0.003), mostly downward. The V reduction (203 of 339 columns removed) lost the most on test; per-client score averaging lowered PR-AUC on new cards, which have no earlier scores to average. The gains the winners reported depended on seeing each card's later transactions.
- **New cards are the hard part.** Test PR-AUC is 0.740 on transactions whose client key appears in the training range and 0.361 on new ones (LightGBM); 57% of test transactions belong to new keys.
- **Engineered features matter:** history, row and client features together carry 44% of the mean absolute SHAP value; the client features alone 8.5%.
- **Decisions did not change:** at a 2% review capacity the expected-cost policy costs $2,073 per 1,000 transactions (`m5-client`: $2,083); XGBoost and the tree mean are not significantly cheaper than LightGBM ([decision report](../../ml/reports/decision/decision.md)).

## How to run

From `ml/` with the data in `data/raw/`:

```bash
make setup                 # now also installs XGBoost and CatBoost (boosting extra)
make consistency           # optional first look: which features are not stable over time
make all                   # prepare → train → evaluate → compare → fuse → decide → errors → figures
make evaluate RUN=m6-first-place && make compare
```

On Apple Silicon (M-series Macs) keep `device: cpu`: neither library trains on the Mac GPU, and both use all CPU cores. If `import xgboost` fails with a `libomp` error, run `brew install libomp` (LightGBM needs the same library). On a machine with an NVIDIA GPU, set `device: cuda` in both sections instead; if CatBoost rejects `PRAUC` on GPU, set `catboost.eval_metric: AUC`.

## Suggested ablation runs (for the report)

`make ablation` runs `m6a`-`m6c` in one command (each in its own `data/ablation/<run>/` directory) and updates `reports/comparison.md`; `m6d` is a manual step. Judge each step on **validation** columns (test once at the end); `make figures` then draws `ablation.png` and `client_segments.png`:

| Run | Change from the previous run |
|---|---|
| `m5-client` | Existing result |
| `m6a-features` | New features only (`selection` and the two new models off) |
| `m6b-selection` | + V reduction and drops |
| `m6c-models` | + XGBoost and CatBoost; `gbdt_mean` and `_pp` rows appear in the report |
| `m6d-consistency` | + columns flagged by `make consistency`, if any, added to `drop_columns` |

Compare each gain with the seed noise in the [tuning report](../../ml/reports/tuning/tuning.md) (about 0.003–0.015 validation PR-AUC) before calling it an improvement.

## Serving

The serving bundle still switches off every history feature, including the new count, client-mean and client-spread features, because the MVP has no online feature store (scope S-9). Row features (`D` normalization, M flags) and the column selection are kept, so the served model also benefits partly. Post-processing would need a per-key running score sum in the service and is not served.
