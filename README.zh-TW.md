# Fraud Decision Service（繁中閱讀版）

英文權威來源：[README](README.md)
類型：完整翻譯
來源版本：英文 README 的 PR #2 版本（f7fd31a），已同步 m5-client 量測註記
同步狀態：待同步（第一名方案改編與 m6 的執行方式及結果，以英文版為準）

把 ML 模型帶進正式環境的詐欺決策服務：版本化評分、依政策輸出放行／送審／拒絕、可稽核的決策紀錄，以及安全的模型上線流程。

> **狀態：可執行的 MVP。** 單一 Python 決策服務在放行／送審／拒絕 API 後方提供 LightGBM 模型服務（[ADR-005](docs/decisions/ADR-005-portfolio-mvp-python-service.md)），並透過 transactional outbox 與 Debezium 將每一筆決策發布至 Kafka（[ADR-006](docs/decisions/ADR-006-outbox-cdc-postgres.md)）；其背後的模型工作（第 1 階段）已完成並附有報告。Shadow consumer 會在請求路徑之外以第二個模型對每筆決策評分並儲存比對結果。驗證（authentication）、schema registry 與 Java 決策服務屬於後續階段。

## 快速開始（無需資料集）

需求：Docker 與 Compose、容器約需 1.5 GB 可用記憶體。

```bash
docker compose up --build -d --wait
scripts/demo.sh
scripts/events-e2e.sh   # 決策事件的 kill test（約一分鐘）
scripts/shadow-latency.sh   # 開啟與關閉 shadow scoring 時的請求延遲比較
docker compose exec shadow python -m fraud_service.shadow_report
docker compose exec shadow python -m fraud_service.shadow_report --json
```

映像檔會在建置時以**合成資料列訓練小型 Demo 模型**，因為 IEEE-CIS 資料與基於其訓練的模型不得對外再散布。`/health` 會檢查資料庫連線（不可用時回傳 503）並回報 `"model_kind": "demo"`。若要提供真實模型服務，請先下載資料（見下方），執行 `make -C ml serve-model`，再執行 `docker compose -f compose.yaml -f compose.real.yaml up`（若要對真實流量執行 shadow 評分，請另行建置未帶 `--report-dir` 的第二個真實模型包，並加上 `--profile real-shadow` 與 `SHADOW_BUNDLE_HOST_DIR` 啟動）。

範例：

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

## 服務做什麼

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

驗證錯誤（422）回應中的 `detail` 項目僅包含 `type`、`loc` 與 `msg`。

- 故障處理遵循 [ADR-003](docs/decisions/ADR-003-failure-routes-to-review.md)，並已針對錯誤、逾時以及 NaN／越界分數完成測試。
- 使用同一 `Idempotency-Key` 的併發請求只會儲存一筆決策與一筆事件（由資料庫約束保證並已測試）。
- 事件遵循版本化 JSON Schema（[decision-made v1](docs/contracts/events/decision-made.v1.schema.json)）；服務本身永不直接呼叫 Kafka，因此事件發布不會拖慢或改變決策。在停止 Kafka Connect 並於 200 筆交易提交後強制終止服務的測試中，重啟後所有事件均成功抵達、無遺失也無幽靈事件，且將整個 topic 重播給 consumer 後計數完全不變（[可靠性報告](docs/operations/reliability-report.md)）。
- 上線服務模型未包含每張卡的歷史特徵（尚未建置線上 feature store）。m5-client 的舊版量測顯示，在測試區間以單一種子評估，服務模型的 PR-AUC 為 0.583，完整模型為 0.580（[服務模型報告](ml/reports/serving/serving.md)，程式版本 `aa4f024`；[評估報告](ml/reports/runs/m5-client/evaluation.md)）。目前的 m6 特徵尚未重跑服務模型量測，m6 的結果請見 [m6-first-place](ml/reports/runs/m6-first-place/evaluation.md)。
- Shadow scoring（S-7）完全不碰請求路徑：在筆電上以 5 組交替進行的 200 筆循序請求量測，開啟 shadow consumer 時請求延遲中位差在 p50 為 +0.61 ms、p99 為 +8.58 ms（容差 10 ms；p99 上升源自單機 CPU 競爭，而非請求路徑等待），且 shadow 失敗只會紀錄原因並儲存，不會影響線上決策（[計畫](docs/plans/shadow.md)、[可靠性報告](docs/operations/reliability-report.md)）。
- CI（[workflow](.github/workflows/ci.yml)）執行 `ml/` 與 `service/` 的 lint 與測試（搭配 Postgres 容器）、建置整套容器並執行 Demo 與 kill-test 腳本。

| 路徑 | 內容 |
|---|---|
| `ml/` | Pipeline：資料檢查、時間切分、特徵、訓練、評估、決策分析、服務模型打包 |
| `service/` | FastAPI 決策服務、Kafka consumer 及其測試 |
| `deploy/connect/` | Debezium outbox connector 設定與註冊腳本 |
| `docs/` | 範圍、決策紀錄（ADR）、dataset card、model card、計畫書 |

## 執行模型 Pipeline（第 1 階段）

需求：[uv](https://docs.astral.sh/uv/)（會依 `ml/uv.lock` 安裝釘選的 Python 3.14 與函式庫）、約 16 GB RAM，以及 IEEE-CIS 資料集。本 repo 不存放原始資料：請先在 Kaggle 接受競賽規則，再以個人 Kaggle API token 執行 `make fetch`，或手動將 `train_transaction.csv` 與 `train_identity.csv` 放進 `data/raw/`。

於 `ml/` 目錄下執行：

| 指令 | 階段 | 輸出 |
|---|---|---|
| `make setup` | 依 lock 檔建立虛擬環境 | `ml/.venv` |
| `make check` | Lint 與單元測試（僅合成資料） | — |
| `make prepare` | 驗證資料、加入時間安全特徵、依時間切分、僅在訓練集擬合前處理 | `data/processed/` + manifest |
| `make train` | Logistic regression、LightGBM、MLP | `data/models/` + manifest（僅限本機） |
| `make evaluate RUN=<name>` | Validation 與 test 指標 | `ml/reports/runs/<name>/` |
| `make compare` | 彙整所有執行結果成表 | `ml/reports/comparison.md` |
| `make tune` | 僅限 validation 的網格搜尋與種子雜訊研究 | `ml/reports/tuning/` |
| `make fuse` | 離線 fusion ablation | `ml/reports/fusion/` |
| `make decide` | 放行／送審／拒絕政策與成本評估 | `ml/reports/decision/` |
| `make errors` | 依區段拆解的誤差分析 | `ml/reports/errors/` |
| `make figures` | 從報告產出簡報圖表 | `ml/reports/figures/` |
| `make serve-model` | 供服務使用的模型包（關閉歷史特徵；傳入 `--report-dir reports/serving`；`fraud_ml.bundle` 另支援 `--seed`、`--review-capacity`、`--scenario`） | `data/serving/`（僅限本機）+ `ml/reports/serving/` |
| `make all` | 除 `tune` 外，從下載到產圖的完整流程 | 上述全部 |

每個階段都會拒絕 manifest 與目前 `ml/params.yaml` 不符的輸入。各參數作用見 [調參指南](docs/ml/tuning-guide.zh-TW.md)（英文權威版：[tuning guide](docs/ml/tuning-guide.md)）。

## 預計架構（後續階段）

```text
Transaction request
  -> Java decision service (Spring Boot; the MVP uses Python, ADR-005)
       -> sync HTTP -> Python inference service (active / canary model)
       -> Redis online features
       -> PostgreSQL: decision log + outbox (one transaction)      [MVP 已完成]
            -> Debezium CDC -> Kafka `fraud.decision-events`       [MVP 已完成]
                 -> shadow-scoring consumer -> inference service (shadow model)
Offline training and evaluation (Python, LightGBM) -> MLflow model registry
OpenTelemetry -> Prometheus / Grafana
```

決策走同步流程；Kafka 只承載不能增加請求延遲的事件。各階段與驗收條件見 [範圍](docs/product/scope.zh-TW.md)（英文權威版：[scope](docs/product/scope.md)）。

## 資料

使用 Kaggle 的 IEEE-CIS Fraud Detection 資料集，以模擬流量方式重播。原始資料不存放在本 repo。條款、時間語意與限制見 [dataset card](docs/data/dataset-card.md)。

## 邊界

- 只做模擬決策；沒有真實付款、銀行或客戶資料。
- 做詐欺評分，不是 AML 或 KYC 合規。
- 公布的效能數字皆為註明硬體上的實驗室量測結果。

## 結果（第 1 階段）

測試區間為訓練與驗證期之後的 88,581 筆交易；硬體、版本與設定載於各報告中。

- LightGBM 測試集 PR-AUC 為 0.580，對比 logistic regression 的 0.363 與 MLP 的 0.432（[比較報告](ml/reports/comparison.md)）。
- 將分數轉為決策：在假設成本與 2% 送審容量下，使用校準後機率 × 金額的政策每 1,000 筆交易成本為 $2,083，對比全部放行的 $5,301 與 LightGBM 分數門檻的 $2,744；在所有測試的三種成本情境下皆為最低（[決策報告](ml/reports/decision/decision.md)）。
- 負面結果亦如實紀錄：將 LightGBM 與 MLP 融合未能通過執行前預先設定的採用規則（[fusion 報告](ml/reports/fusion/fusion.md)）。
- 限制、漂移與預期用途：[model card](docs/ml/model-card.md)。

## 文件

從 [docs/INDEX.md](docs/INDEX.md) 開始。
