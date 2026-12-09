# 金融欺诈决策服务（fraud-decision-service）项目概括性调研报告

> **文档说明与调研基准**
> - **定位**：本文档为基于仓库一手源码、工程配置、实测报告与英文权威文档整理的**项目调研参考文档**（非权威规范）。项目范围、验收标准与架构决策以 [docs/product/scope.md](../product/scope.md) 及 [docs/decisions/](../decisions/) 为准。
> - **调研基准**：基于仓库当前提交 `e85be62` 核查，工作区无未提交变更。
> - **项目主题与数据集**：使用机器学习模型对无卡交易（card-not-present）进行实时欺诈风险评分与决策；训练及离线评估基于 Kaggle [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) 数据集回放模拟（所有决策均为模拟，不涉及真实支付网络、银行或真实客户数据，见 [README.md](../../README.md) 与 [docs/data/dataset-card.md](../data/dataset-card.md)）。
> - **边界标注约定**：文中严格区分**已实现内容**、**文档已规划但未实现内容**、**【推测 / 建议拓展】**以及**【待确认】**事项；所有性能或效果指标均来自仓库实测报告，不将目标值作为结果陈述。

---

## 一、项目当前的整体架构

### 1.1 已落地的当前运行架构

项目当前已形成**“离线 ML 流水线 + 在线单体 Python 决策服务 + PostgreSQL Outbox CDC + Kafka 异步双消费者”**的可运行 MVP 架构（依据 [README.md](../../README.md)、[ADR-005](../decisions/ADR-005-portfolio-mvp-python-service.md)、[ADR-006](../decisions/ADR-006-outbox-cdc-postgres.md) 及源码核实）：

```text
[离线侧 ml/ (fraud-ml)]
  IEEE-CIS 原始数据 / 合成数据
    ──> 数据校验、时间安全特征工程、按时间切分、训练集拟合预处理
    ──> 模型训练 (LR / LightGBM / MLP) 与评估 / 调参 / 成本决策分析 / 打包
    ──> 输出服务模型包 (lightgbm.txt + preprocessor.json + policy.json + bundle.json)

[在线与异步侧 service/ (fraud-service) + compose.yaml]
  Client ──HTTP (POST /v1/decisions)──> FastAPI 决策服务 (decision)
                                          ├─ 输入与十进制金额校验
                                          ├─ 幂等键检查与并发防重
                                          ├─ 复用 fraud_ml 特征/预处理 + LightGBM 推理
                                          ├─ 版本化阈值策略 (approve / review / decline)
                                          ├─ 故障/超时兜底强制路由至 review (ADR-003)
                                          └─ 单事务写入 PostgreSQL (decisions + outbox)
                                                │
                                      PostgreSQL WAL (pgoutput)
                                                │
                                      Debezium Outbox Router (Kafka Connect)
                                                │
                                      Kafka Topic: fraud.decision-events
                                        ├─> consumer (决策计数聚合，按 event_id 去重)
                                        └─> shadow   (第二模型旁路影子打分，落库对比)
```

各核心组成模块（均已在代码与编排配置中落地）：
- **`ml/`（包名 `fraud-ml`，见 `ml/pyproject.toml`）**：Python 3.14 环境下的离线训练、评估、决策分析与服务模型打包模块，使用 `LightGBM` 作为主模型，`LogisticRegression` 与 `MLP` 作为对比模型。
- **`service/`（包名 `fraud-service`，见 `service/pyproject.toml`）**：基于 FastAPI 的在线决策服务以及两个独立 Kafka 消费者进程（`consumer`、`shadow`）。`service/` 以 editable 依赖直接引用 `ml/`，确保线上推理与离线训练复用同一套特征工程和预处理逻辑。
- **`deploy/connect/`**：Debezium PostgreSQL Outbox Connector 配置（`decision-outbox.json`）与幂等注册脚本（`register.sh`）。
- **容器编排（[compose.yaml](../../compose.yaml) 与 [Dockerfile](../../Dockerfile)）**：本地一键启动 7 个容器（`postgres`、`kafka` KRaft 单节点、`connect`、`connect-init`、`decision`、`consumer`、`shadow`）。镜像构建时会基于合成数据自动生成两套 demo 模型包（`/app/bundles/demo` 与 `/app/bundles/shadow`），从而无需原始 Kaggle 数据即可运行完整链路；另有 [compose.real.yaml](../../compose.real.yaml) 支持挂载本地训练的真实模型目录 `./data/serving` 供 `decision` 服务使用（注：当前 `compose.real.yaml` 仅覆写 `decision` 服务，未覆写 `shadow`）。
- **持续集成（[.github/workflows/ci.yml](../../.github/workflows/ci.yml)）**：包含 `ml`、`service`（含 Testcontainers PostgreSQL 集成测试）和 `image`（Docker Compose E2E 与 kill test）三个 CI 任务，全程使用合成数据验证。

### 1.2 仅在架构文档中规划、尚未落地的组件（规划中 / 未实现）

根据 [docs/product/scope.md](../product/scope.md)、[README.md](../../README.md)（Planned architecture）及 [ADR-002](../decisions/ADR-002-java-decision-python-inference.md)，以下规划组件**尚未在代码中实现**：
- **Java (Spring Boot) 决策服务与独立 Python 推理服务拆分**：[ADR-002](../decisions/ADR-002-java-decision-python-inference.md) 原规划拆分双服务，但已被 [ADR-005](../decisions/ADR-005-portfolio-mvp-python-service.md) 暂缓；目前全部在线逻辑位于单个 Python FastAPI 服务内，且正式 OpenAPI 契约（除 FastAPI 自动生成的 `/openapi.json` 外）和 `docs/domain/decision-policy.md` 尚未编写（见 [docs/INDEX.md](../INDEX.md)）。
- **Redis 在线特征存储（S-9）**：当前线上服务模型显式关闭了跨交易历史统计特征，Redis 及其降级模式尚未实现。
- **服务间认证 OAuth2 Client Credentials（S-5）**、**断路器与有界重试（S-4 的部分机制）**：当前无服务间认证，跨服务断路器与重试机制待拆分后补充。
- **MLflow 模型注册表、灰度发布（Canary）与一键回滚（S-8）**。
- **Schema Registry 及其 CI 兼容性校验（S-13）**：当前仅在单元测试中使用本地 JSON Schema 校验事件格式。
- **可观测性栈（S-11）**：OpenTelemetry 链路追踪与 Prometheus / Grafana 监控看板尚未搭建（当前仅有应用日志、数据库 `latency_ms` 记录与 `/health` 端点）。
- **本地 Kubernetes + Helm 部署（S-14）** 与 **可选的延迟标签回流关联（S-16）**。

---

## 二、主要业务流程

### 2.1 离线训练、评估与服务打包流程（`ml/`）

离线流水线由 `ml/Makefile` 编排，各阶段通过 `manifest.json`（记录参数哈希、输入输出 SHA-256、Git 状态）进行强契约交接，参数或产物不匹配时下游阶段拒绝执行（见 `ml/src/fraud_ml/manifest.py`）：

1. **数据获取与准备（`make fetch` -> `make prepare`）**：拉取 IEEE-CIS 有标签训练集（`train_transaction.csv` 与 `train_identity.csv`），按 `TransactionID` 关联校验后，构建严格“时间安全”（无未来数据泄漏、不使用标签）的行级特征、日偏移特征及历史分组/Client Proxy 统计特征；随后按 `TransactionDT` 顺序切分为 70% 训练 / 15% 验证 / 15% 测试集（不跨时间戳），并**仅在训练集**上拟合 JSON 格式的 `Preprocessor`。
2. **多模型训练（`make train`）**：验证 manifest 后仅读取 train 与 valid，训练 Logistic Regression（Baseline）、LightGBM（主模型，按 validation PR-AUC 早停）与 MLP（对比模型）。
3. **评估、调参、融合与成本决策分析**：
   - `make evaluate` / `make compare`：在验证集与测试集输出区分度、校准度（ECE/Brier）、固定审核率召回率及 4 个时间切片漂移报告。
   - `make tune`：仅在 train/valid 上进行超参网格搜索与多种子稳定性测试。
   - `make fuse`：在验证集前后半切分上验证模型融合消融（S-18）。
   - `make decide` / `make errors` / `make figures`：以整数美分建模比较“纯分数阈值策略”与“校准概率 × 交易金额期望成本策略”（S-17），按交易分段拆解误差，并纯离线绘制展示图表（S-19）。
4. **服务模型打包（`make serve-model` / `make demo-model`）**：关闭所有历史统计特征（`serving_params()`），在真实数据或合成数据上重新训练 LightGBM，并在验证集按 2% 审核容量拟合静态双阈值策略，输出 `lightgbm.txt`、`preprocessor.json`、`policy.json` 与 `bundle.json`（见 `ml/src/fraud_ml/bundle.py`）。

### 2.2 在线实时决策与失败兜底流程（`POST /v1/decisions`）

客户端发起同步 HTTP 决策请求后，FastAPI 服务（`service/src/fraud_service/app.py`、`model.py`、`store.py`）依次执行：

1. **严格输入校验**：禁止未知顶层字段与 `fields` 中未注册的原始特征字段；交易金额必须以十进制字符串传入（遵循禁止二进制浮点表示金额的规范）；拦截 `NaN` / `Infinity` 等非有限值，否则返回 `422`。
2. **幂等性控制**：当请求携带 `Idempotency-Key` 时，结合规范化请求体哈希查询 `decisions` 表；同键同体直接返回历史结果并标记 `Idempotent-Replayed: true`（不重复打分与写事件），同键异体返回 `409` 冲突。
3. **同源特征推理与策略裁决**：在带超时保护（默认 `SCORE_TIMEOUT_MS=500`）的线程池中调用 `fraud_ml` 同款特征转换、预处理及 LightGBM 预测，依据版本化阈值映射为 `approve`、`review` 或 `decline`。
4. **失败路由转人工复核（[ADR-003](../decisions/ADR-003-failure-routes-to-review.md)）**：一旦模型推理超时、抛出异常或产出非 `[0, 1]` / `NaN` 分数，强制返回 `outcome="review"`、`score=None` 并记录故障原因（`model_timeout` / `model_error` / `invalid_score`），绝不自动放行 `approve`。
5. **单事务持久化与 Outbox 写入**：在同一 PostgreSQL 事务中向 `decisions` 与 `outbox` 表写入记录（利用数据库唯一约束兜底并发幂等竞争），确保决策落库与事件发布意图原子一致。

### 2.3 异步事件分发与影子打分流程

1. **CDC 事件路由**：PostgreSQL 逻辑复制槽将 `outbox` 新增记录经 Debezium Outbox Router 投递至 Kafka `fraud.decision-events` 主题（message key 为 `decision_id`，遵循 [decision-made.v1.schema.json](../contracts/events/decision-made.v1.schema.json)）；服务主进程不直接访问 Kafka，避免消息中间件抖动拖慢决策响应。
2. **结果计数消费（`fraud_service.consumer`）**：关闭自动提交 offset，在同一数据库事务中以 `event_id` 去重并累加各 `model_version` 的决策分布计数后，再同步提交 Kafka offset，保证重放与重启不重复计数。
3. **旁路影子打分（`fraud_service.shadow`）**：从事件中的 `request` 快照提取原始请求，使用第二套模型 bundle（`SHADOW_BUNDLE_DIR`）独立计算分数与决策并写入 `shadow_scores` 表，同时支持通过 `python -m fraud_service.shadow_report` 输出对比报告。影子链路异常仅记录错误状态与截断日志入库，不影响主业务决策。

---

## 三、已实现的功能

### 3.1 功能模块汇总（经源码与测试核实）

| 范围编号 | 模块/能力 | 实际实现内容与主要位置 |
|---|---|---|
| **S-1** | 离线可复现 ML 流水线 | Kaggle 拉取、数据校验、无泄漏时间切分、时间安全特征工程（含 Client Key）、训练集拟合 JSON 预处理、SHA-256 manifest 校验、LR/LightGBM/MLP 训练与评估调参（`ml/src/fraud_ml/`） |
| **S-17** | 决策层成本评估 | 基于整数美分的 3 种假设成本场景 × 4 种审核容量对比，含 Bootstrap 置信区间与时间切片审核率漂移分析（`ml/src/fraud_ml/decide.py`） |
| **S-18** | 离线融合消融实验 | 验证集前后半防泄漏堆叠测试，评估 `rank_mean` / `blend` / `stack` 与模型误差相关性（`ml/src/fraud_ml/fusion.py`） |
| **S-19** | 课程展示图表与大纲草稿 | 从已提交 JSON 报告纯离线生成 8 张图表（`ml/reports/figures/`）；12 页演讲大纲草稿（[docs/presentation/outline.md](../presentation/outline.md)） |
| **S-2 / S-3 (MVP)** | 在线实时决策服务 | Python FastAPI 单体服务（`GET /health`、`POST /v1/decisions`）、Bundle 打包工具、输入与十进制金额校验、数据库级并发幂等与决策审计日志（`service/src/fraud_service/`） |
| **S-4 (部分)** | 推理故障兜底路由 | 已实现超时、异常、无效/NaN 分数强制转 `review`；断路器与有界重试尚未实现（`service/src/fraud_service/app.py`） |
| **S-6** | Transactional Outbox + CDC | Postgres 单事务写 `decisions` + `outbox`、Debezium Outbox Router 推 Kafka、事件 JSON Schema、幂等计数消费者（`deploy/connect/`、`service/src/fraud_service/consumer.py`） |
| **S-7** | 异步影子打分与对比 | 事件携带请求快照、`shadow` 消费者旁路推理与异常隔离落库、`shadow_report` Markdown 报告（`service/src/fraud_service/shadow.py`、`shadow_report.py`） |
| **工程保障** | 自动化测试、E2E 与 CI | `ml/tests/`（15 个测试文件，62 个测试函数含防泄漏验证）、`service/tests/`（4 个测试文件，34 个测试函数含 Testcontainers Postgres 并发与故障注入）、`scripts/{demo,events-e2e,shadow-latency}.sh` 及 GitHub Actions CI |

### 3.2 仓库中已有实测报告的关键结果（非目标值）

> 注：以下均为仓库内已有生成报告或可靠性报告中的实测数字，已注明测试条件与限制。

1. **离线模型效果（Phase 1，run `m5-client`，单种子 42；测试集 88,581 笔、欺诈率 3.48%；硬件 macOS arm64 / 8 CPU / 16 GB RAM，见 [ml/reports/comparison.md](../../ml/reports/comparison.md) 与 [docs/ml/model-card.md](../ml/model-card.md)）**：
   - **LightGBM（主模型）**：Test **PR-AUC 0.5796**，ROC-AUC 0.9091，ECE 0.0198，Brier 0.0232；在 1% 审核率下 Recall 0.256（Precision 0.889），在 5% 审核率下 Recall 0.635（Precision 0.442）。
   - **对比模型**：MLP Test PR-AUC 0.4321（ROC-AUC 0.8762）；Logistic Regression Baseline Test PR-AUC 0.3628（ROC-AUC 0.8411）。
   - **调参多种子稳定性（[ml/reports/tuning/tuning.md](../../ml/reports/tuning/tuning.md)）**：最优网格（`num_leaves=127, min_child_samples=50`）在 3 个种子下验证集 PR-AUC 均值 0.6533、标准差 0.0028。
2. **融合消融阴性结论（[ml/reports/fusion/fusion.md](../../ml/reports/fusion/fusion.md)）**：
   - 预置采纳规则要求融合模型相对单 LightGBM 的 Test PR-AUC 提升 `>= 0.005` 且赢下全部 4 个测试时间片；实际选出的 `stack` 仅提升 `+0.0002` 且仅赢 3/4 时间片，故**不采纳融合，保留单 LightGBM**。
3. **决策层成本模拟（[ml/reports/decision/decision.md](../../ml/reports/decision/decision.md)，基于假设成本参数，非真实银行财务数据）**：
   - 在 `base` 场景 + 2% 审核容量下，每 1,000 笔交易预期成本：全放行 $5,301、LightGBM 分数阈值 $2,744（节省 48.2%）、**校准后期望成本策略 `lightgbm_expected_cost` $2,083（节省 60.7%）**；该策略在全部 3×4=12 组场景下成本最低，但测试集后期存在时间漂移（2% 容量设定下实际审核率升至 2.39%–2.42%）。
4. **无历史特征在线模型对比（[ml/reports/serving/serving.md](../../ml/reports/serving/serving.md)）**：
   - 关闭历史统计特征后的服务模型（版本 `real-6591f2492691`，注：报告生成时工作区为 dirty 状态）单种子 Test PR-AUC 为 **0.5828**、ROC-AUC 0.9038，与含历史特征的全量模型（0.5796 / 0.9091）在测试集上 PR-AUC 接近。
5. **事件可靠性与影子延迟实测（[docs/operations/reliability-report.md](../operations/reliability-report.md)，Apple M1 / 16 GB RAM / OrbStack Docker，使用 demo 合成模型）**：
   - **Outbox + CDC Kill Test（2026-11-15，`scripts/events-e2e.sh 200`）**：停止 Connect 并提交 200 笔决策（连同既有 52 笔共 252 笔）后对 `decision` 发送 `SIGKILL`，重启恢复后 252 条事件全部送达 Kafka（0 丢失、0 幻影事件），`consumer` 重置 offset 全量重放后计数仍保持 252。
   - **Shadow 正确性与延迟影响（`scripts/events-e2e.sh 50` 与 `scripts/shadow-latency.sh 5 200 10`）**：Kill Test 与重放后 `shadow_scores` 与主决策 1:1 精确对齐（50/50 全部 `scored`）；5 组交替 200 笔顺序请求对比中，开启 shadow 时主服务中位延迟变化 **p50 +0.61 ms、p99 +8.58 ms**（处于 10 ms 容差内；p99 抖动源于单机同宿主 CPU 争用，且该测试为顺序请求，未覆盖高并发负载）。

---

## 四、后续可行的拓展与开发方向

### 4.1 仓库文档中已明确规划的方向

依据 [docs/product/scope.md](../product/scope.md)、[docs/INDEX.md](../INDEX.md) 及已接受的 ADR：
1. **完成 Phase 2 剩余项**：
   - 按 [ADR-002](../decisions/ADR-002-java-decision-python-inference.md) 拆分 **Java (Spring Boot) 决策服务**与独立 **Python 推理服务**，并补齐正式 OpenAPI 契约与 `docs/domain/decision-policy.md`。
   - 补齐 **S-4** 跨服务断路器与有界重试、**S-5** OAuth2 Client Credentials 服务间认证，以及 **S-10** 离线/在线打分一致性自动化校验。
2. **完成 Phase 3 剩余项（S-13）**：
   - 引入 Schema Registry 并在 CI 中执行事件 Schema 向后兼容性检查。
3. **推进 Phase 4（上线治理、在线特征、观测性与压测）**：
   - **S-8**：引入模型版本注册表（规划为 MLflow）、按比例灰度路由（Canary）与一键回滚，并补齐 `docs/operations/model-rollout.md`。
   - **S-9**：引入 **Redis** 在线特征存储，为在线模型恢复历史统计与 Client Key 特征，同时定义 Redis 不可用时的降级策略。
   - **S-11**：建设 OpenTelemetry 分布式追踪与 Prometheus / Grafana 看板（覆盖延迟、错误率、转审率、消费者 lag、特征缺失率、分数分布漂移）。
   - **S-12**：按 `TransactionDT` 回放历史流量并开展**高并发负载压测**，形成带硬件与并发参数的正规压测报告。
   - **S-16（可选）**：实现延迟标签回流关联（Delayed-label join）与事后线上效果追踪。
4. **推进 Phase 5（S-14）**：
   - 编制本地 Kubernetes + Helm 部署清单，确保新模型版本在就绪探针（readiness）通过后再承接流量。

### 4.2 基于当前代码差距的额外拓展建议（【推测 / 建议拓展】）

以下方向未列入当前 Scope 验收条文，但结合当前源码差距具有较高工程与业务价值：
1. **将离线最优的“期望成本策略”落地至在线服务（【推测 / 建议拓展】）**：当前离线 `make decide` 显示基于校准概率与交易金额的期望成本策略在所有测试场景中显著优于静态分数阈值，但在线 `bundle.py` 与 `fraud_service/model.py` 目前仅支持静态双阈值 `Policy`。后续可将概率校准器（如 Isotonic 映射表）与金额敏感决策逻辑打包进模型 bundle，同时解耦评估“概率校准”与“金额加权”的各自贡献（[docs/ml/model-card.md](../ml/model-card.md) 亦指出二者当前未解耦）。
2. **扩展真实模型的 Shadow 编排与资源隔离（【推测 / 建议拓展】）**：当前 `compose.real.yaml` 仅挂载了主决策服务的真实模型，且可靠性报告显示单机 CPU 争用会推高 p99。可补充真实 challenger 模型的 Compose 挂载配置，并在生产/压测编排中为 `shadow` 分配独立的 CPU 配额或算力节点。
3. **Outbox 归档清理与消费者死信队列（DLQ）（【推测 / 建议拓展】）**：目前为便于验证 Kill Test，`outbox` 表长期保留全部历史行（[ADR-006](../decisions/ADR-006-outbox-cdc-postgres.md)），且消费者遇非法事件会直接终止进程。长期运行场景下建议增加基于时间窗口的 outbox 归档清理机制及消费者 DLQ 隔离告警。
4. **面向时间漂移的人工审批定期重校准流程（【推测 / 建议拓展】）**：针对离线报告观察到的审核率随时间上漂问题，在遵循 Scope“不做全自动重训/自动上线”的前提下，可增设人工触发与审批的阈值/校准器周期性重拟合流程。
5. **人工复核队列视图与字段级特征贡献（【推测 / 建议拓展】）**：当前 `review` 仅记录决策日志与事件；可基于事件流构建轻量级审核工单与字段级贡献度（如 LightGBM TreeSHAP Top-K）辅助人工复核并反哺 S-16 标签回流（需注意 IEEE-CIS 匿名字段不可编造业务含义）。
6. **同步中文阅读文档（【推测 / 建议拓展】）**：仓库内 [README.zh-TW.md](../../README.zh-TW.md) 当前仍标注待同步且停留在早期“无可执行代码”阶段，建议依据最新英文权威文档同步更新，以免误导中文读者。

### 4.3 无法从现有信息确认的事项（【待确认】）

- **课程展示具体要求与截止时间（【待确认】）**：[docs/product/scope.md](../product/scope.md) 的 Open questions 中尚未明确课程截止日期、最终展示形式/页数及是否允许公开仓库。
- **Java 服务拆分的具体排期与演进取向（【待确认】）**：虽然 [ADR-002](../decisions/ADR-002-java-decision-python-inference.md) 仍在有效列表且 Scope Phase 2 保留了 Java 拆分，但鉴于 Python MVP 已完成且提前落地了 Phase 3 主体（[ADR-005](../decisions/ADR-005-portfolio-mvp-python-service.md)、[ADR-006](../decisions/ADR-006-outbox-cdc-postgres.md)），后续是否严格按原计划拆分 Java 服务还是继续深化 Python 平台能力需由项目负责人确认。
- **真实业务成本参数与 SLA 阈值（【待确认】）**：`make decide` 中的审核单价、拒付损失及误拒客户摩擦成本均属于模拟假设（见 [ml/reports/decision/decision.md](../../ml/reports/decision/decision.md)），真实业务部署时的阈值与 SLA 尚待业务方定义。
- **高并发场景下的真实系统吞吐与尾延迟上限（【待确认】）**：仓库目前仅有单机顺序请求的延迟对比数据（`scripts/shadow-latency.sh`），尚无多并发压测报告（S-12 待实施）。
