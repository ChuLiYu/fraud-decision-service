# Presentation outline

Status: draft with real results (run `m6-first-place` and ablation, 2026-12-02). Format: 5 speakers, **3–6 minutes each** (aim for about 5, total about 25 minutes). Figures come from `make figures` in [`ml/reports/figures/`](../../ml/reports/figures/); every number below is copied from the linked report and must be re-read if the pipeline is rerun.

Story in one line: *a good fraud model is not enough; what matters is the decision it drives, under a review budget, real costs, drift, and the rule that the system may only use the past.*

Pace: about one slide per minute; a speaker who runs long drops the slide marked *(optional)*.

## How the talk meets the grading rubric

| Rubric line (25% each) | What earns the top band | Where |
|---|---|---|
| Creativity: "highly original idea or novel approach" | (1) the Kaggle winners' look-ahead techniques rebuilt for a live system, with an honest test of whether they still work; (2) the model judged by decision cost, not only AUC | Speakers 2 and 4 |
| Presentation: "organized, engaging, clearly explains technical details and results" | One message per slide (figure titles are the messages); each speaker ends with the question the next one answers | All |
| Comprehensiveness: "data preparation, model development, evaluation, discussion of results" | EDA, leakage-safe split, features, selection, tuning with seed noise, five models, ablation, SHAP, decision cost, drift, limitations | Speakers 1–5 |
| Coding: "efficient, well-structured, thoroughly commented, minimal errors" | Staged pipeline with manifests, one command per stage, docstrings enforced by lint, 83 tests including leakage tests, CI | Speaker 5 |

## Speaker 1 — Problem and data (about 5 minutes, 5 slides)

1. **Title and question.** Approve, review or decline each card-not-present transaction at the lowest cost. Costs are scenario assumptions; no real bank data.
2. **Data and split.** 590,540 labelled transactions over 182 days, 431 mostly masked columns, 24.4% with identity data. Split by time: 70% train, 15% validation, 15% test. Figure: `eda_volume.png` ([EDA](../../ml/reports/eda/eda.md)).
3. **Fraud is rare.** 3.52% in training, between 1.9% and 5.1% per week. Accuracy is meaningless; we report PR-AUC, recall at a review budget, and cost. Figure: `eda_fraud_rate.png`.
4. **Messy data** *(optional)*. Identity columns 84.5% missing, V columns 43.0%; the V columns fall into 15 missing-value groups. Figure: `eda_amount.png`.
5. **The winners' key insight, checked on our data.** Of 62,024 client keys with 2+ transactions, 96.7% are always legitimate, 1.8% always fraud, 1.5% mixed: labels belong to cards. Figure: `eda_clients.png`. Hand-off: *can a live system use this?*

## Speaker 2 — Features that may only look back (about 5 minutes, 4 slides)

6. **Leakage-safe pipeline.** fetch → prepare → train → evaluate → explain / decide → figures; everything fitted on train; test used once per result; five leakage rules, each with a test.
7. **What the 1st-place team did and why we could not copy it.** Their client aggregates and post-processing use a card's *later* transactions. Table: kept / rebuilt as past-only / left out ([mapping](../ml/first-place-adaptation.md)).
8. **Our past-only version.** Client key `card1 + addr1 + card start day`; earlier-transaction means, spread (std 0 ≈ one card), counts; amount per client and product; V reduction (203 of 339 columns removed) fitted on train only.
9. **Did it work? The honest answer.** Figure: `ablation.png`. Validation PR-AUC 0.676 → 0.673 → 0.670 → 0.671 (XGBoost): every step within about one seed standard deviation (0.003). Without the future, the winners' gain disappears ([results](../ml/first-place-adaptation.md#results-on-the-real-data)). Hand-off: *which model, and what does it look at?*

## Speaker 3 — Models and what they learned (about 5 minutes, 4 slides)

10. **Five models.** Test PR-AUC: logistic regression 0.407, MLP 0.427, CatBoost 0.535, LightGBM 0.565, XGBoost 0.573. Trees win clearly; among trees the gaps are small. Figure: `review_tradeoff.png` ([comparison](../../ml/reports/comparison.md)).
11. **New cards are the hard part.** Test PR-AUC 0.740 on cards seen in training, 0.361 on new cards; 57% of test transactions are new cards. Figure: `client_segments.png`.
12. **What drives the score.** Our engineered features carry 44% of mean |SHAP| (history 20.8%, row 14.9%, client 8.5%); the top raw features are C13, C1 and the email domain. Figure: `explain_families.png` ([explanation](../../ml/reports/explain/explain.md)).
13. **How big is noise?** *(optional)* Three seeds per setting; a gain under about two standard deviations is not an improvement. Figure: `seed_noise.png`. Hand-off: *a score is not a decision.*

## Speaker 4 — From score to decision (about 5 minutes, 4 slides)

14. **Three outcomes, real constraints.** Approve / review / decline; costs in integer cents; review-team capacity as a limit. Two policies: score thresholds vs expected cost (calibrated probability × amount).
15. **Decision cost.** At 2% review capacity: approve everything $5,301 per 1,000 transactions, LightGBM thresholds $2,719, expected cost $2,073 (61% saving). Expected cost saves $646 more than thresholds (95% interval $476–$851). Figure: `decision_cost.png` ([decision](../../ml/reports/decision/decision.md)).
16. **Robust to our cost guesses.** Cheapest in all 12 combinations of 3 cost scenarios × 4 capacities. Figure: `sensitivity.png`.
17. **Drift after deployment.** Validation PR-AUC falls from 0.80 to 0.55 across time slices; fixed thresholds send up to 2.45% to review instead of 2%. Figures: `time_drift.png`, `review_drift.png`. Hand-off: *how do we know all this is trustworthy?*

## Speaker 5 — Engineering, limits, takeaways (about 5 minutes, 4 slides)

18. **Engineering quality.** One command per stage; manifests with hashes, params and commit; reports generated, never hand-edited; lint enforces docstrings; 83 tests, for example "flip test labels → nothing learned changes" and "change later rows → earlier features unchanged"; CI. Training on an M5 Pro: LightGBM 2.6 min, XGBoost 5.2, CatBoost 9.9.
19. **Negative results we report.** Fusion with the MLP failed its pre-set rule ([fusion](../../ml/reports/fusion/fusion.md)); the 1st-place adaptation did not beat the simpler run; per-client averaging hurt new cards.
20. **Limitations.** Anonymized historical data; assumed costs; card fields are not verified identity; one seed per run; the expected-cost gain mixes calibration and amount.
21. **Three takeaways.** (1) Copying a Kaggle winner is not enough: a live system cannot see the future, and the gain depended on it. (2) Judge a fraud model by decision cost: the same model costs 24% less with a better decision rule. (3) Plan for drift and for new cards. Then questions.

Optional demo, only if time allows (1 minute): `docker compose up --build -d --wait`, then `scripts/demo.sh` (low- and high-risk request, replayed request, 409 conflict, 422 invalid amount).
