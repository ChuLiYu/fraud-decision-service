# 改編 IEEE-CIS 第一名方案（繁中閱讀版）

英文權威來源：[first-place-adaptation.md](first-place-adaptation.md)
類型：完整翻譯
來源版本：與英文同一次提交，docs/ml/first-place-adaptation.md
同步狀態：已核對

狀態：程式完成並以合成資料測試；**尚無真實資料的結果**。只有在 IEEE-CIS 資料上跑完 `make all` 並提交產生的報告後，這裡才會出現數字（AGENTS.md：目標不是結果）。

來源：Chris Deotte〈1st Place Solution – Part 1〉（Kaggle 討論 111284，2019）；Konstantin Yakovlev 與 Chris Deotte〈1st Place Solution – Part 2〉（Kaggle writeup，2019）。決策紀錄：[ADR-007](../decisions/ADR-007-first-place-adaptation.md)。

## 一段話說明核心想法

資料的標籤規則是：一張卡只要回報一次 chargeback，之後整張卡都標為詐欺。因此第一名團隊預測的是**詐欺客戶（卡），而不是單筆交易**。客戶以 `card1 + addr1 + D1n` 近似，其中 `D1n = 交易日 − D1`，即這張卡第一次出現的日期。這個鍵本身從不當作特徵（多數測試客戶是新客戶），而是把**以鍵分組的聚合值**（平均、標準差、計數）交給模型，用來描述模型沒見過的客戶。他們也縮減了 339 個 `V` 欄位、逐一檢查特徵的**時間一致性**、混合 **CatBoost、LightGBM、XGBoost**，最後**對每個客戶的預測取平均**。

## 本專案如何處理每項技巧

第一名為排行榜最佳化，使用了所有列，包括之後的交易。本專案是在交易到達時就做決策的服務，因此每個特徵都只能用該交易與**更早**的交易計算（資料卡，洩漏規則 2）。所以每項技巧不是保留、改寫成只看過去，就是不採用：

| 第一名技巧 | 本專案 | 位置 | 狀態 |
|---|---|---|---|
| 客戶鍵 `card1 + addr1 + D1n`，不直接使用 | 相同的鍵，從不當特徵 | `features.client_key` | 保留（`m5-client` 已有） |
| 正規化 `D` 欄：`Dn = 日 − D` | D1、D2、D3、D4、D5、D10、D11、D15 的 `fe_<D>_start` | `features.day_offsets` | 保留 |
| 以鍵聚合：C、M、D、V 欄的平均 | 該鍵**更早**交易的平均；包含 `TransactionAmt`、M 旗標與團隊點名的 V 欄（V127、V136、V307、V309、V320） | `features.client_means`、`binary_flags` | 改寫為只看過去 |
| `groupby(uid).C14.std()`：0 代表一張卡，>0 代表鍵混了多張卡 | C1、C13、C14、金額、D10n、D15n 在更早交易上的標準差 | `features.client_stds` | 改寫為只看過去 |
| 每個鍵的相異值數 | 更早出現過的相異 email、裝置、瀏覽器數 | `features.client_nunique` | 保留 |
| 卡、地址、email、裝置的頻率編碼 | 同值的**更早**列數 | `features.count_keys` | 改寫為只看過去 |
| 依客戶與產品正規化金額 | 金額 ÷ 相同鍵與 `ProductCD` 更早交易的平均金額 | `features.group_keys` | 改寫為只看過去 |
| `V` 縮減：依缺失結構分組，保留不相關子集 | 相同，只在訓練區間擬合；門檻 0.75 | `selection.v_reduce`、`ml/src/fraud_ml/select.py` | 保留（未實作 PCA 與組平均版本） |
| 刪除 V322–V339（時間一致性不合格） | 相同 | `selection.drop_columns` | 保留 |
| 時間一致性檢驗：單一特徵，第一個月 → 最後一個月 | 相同檢驗，但**只在訓練區間內**；產出候選清單，由人決定 | `make consistency`、`ml/src/fraud_ml/consistency.py` | 以報告形式保留 |
| 模型：CatBoost、LightGBM、XGBoost | 三者皆有；XGBoost 設定參考第一名 notebook | `xgboost`、`catboost` 區段 | 新增 |
| 最終混合：等權平均（另有 stack） | 已訓練樹模型的等權平均 `gbdt_mean`；不擬合任何東西 | `evaluate.score_all` | 保留（stack 已由既有的融合消融涵蓋） |
| 後處理：把每筆預測換成該客戶的平均預測 | 本筆分數與**同鍵在同一評分區間內更早分數**的平均；報告為 `<model>_pp` | `postprocess`、`ml/src/fraud_ml/postprocess.py` | 改寫為只看過去 |
| 驗證：已知 vs 未知客戶 | 每個模型分別評估鍵曾在訓練區間出現（`known`）與新客戶的交易 | 評估報告「Client segments」 | 新增 |
| 多種 holdout、以月分組 GroupKFold、對抗驗證、客戶層級 holdout | — | — | 未做；專案維持單一時間切分，測試區間只用一次 |
| 使用之後交易的聚合；鍵層級對 V 組做 PCA | — | — | 不採用：會看未來或非必要 |

兩個後果值得明說：

1. **只看過去的聚合在客戶最初幾筆交易上較弱。** 第一名對客戶全部列的平均在第一筆就已有資訊；這裡每個客戶的第一筆都沒有歷史。因此結果會低於排行榜數字（排行榜用的是競賽測試集上的 ROC-AUC，與本專案自己的測試區間 PR-AUC 不可比）。
2. **後處理用的是分數而非標籤，且從不混入訓練區間的分數。** 訓練分數是樣本內分數，會把訓練標籤帶進平均。

## 執行方式

在 `ml/` 下，資料放在 `data/raw/`：

```bash
make setup                 # 現在也會安裝 XGBoost 與 CatBoost（boosting extra）
make consistency           # 可選：先看哪些特徵在時間上不穩定
make all                   # prepare → train → evaluate → compare → fuse → decide → errors → figures
make evaluate RUN=m6-first-place && make compare
```

Apple Silicon（M 系列 Mac）請維持 `device: cpu`：兩個函式庫都無法用 Mac GPU 訓練，會使用所有 CPU 核心。若 `import xgboost` 出現 `libomp` 錯誤，執行 `brew install libomp`（LightGBM 也需要這個函式庫）。有 NVIDIA GPU 的機器，改把兩個區段的 `device` 設為 `cuda`；若 CatBoost 在 GPU 上不接受 `PRAUC`，把 `catboost.eval_metric` 設為 `AUC`。

## 建議的消融實驗（給報告用）

`make ablation` 一個指令跑完 `m6a`-`m6c`（各自放在 `data/ablation/<run>/`）並更新 `reports/comparison.md`；`m6d` 需手動。以**驗證**欄判斷每一步（最後才看一次測試）；之後 `make figures` 會畫出 `ablation.png` 與 `client_segments.png`：

| Run | 相對上一個 run 的改動 |
|---|---|
| `m5-client` | 既有結果 |
| `m6a-features` | 只加新特徵（`selection` 與兩個新模型關閉） |
| `m6b-selection` | + V 縮減與刪除清單 |
| `m6c-models` | + XGBoost 與 CatBoost；報告出現 `gbdt_mean` 與 `_pp` 列 |
| `m6d-consistency` | + 若 `make consistency` 標出欄位，把它們加入 `drop_columns` |

宣稱改善前，先把每個增益與[調參報告](../../ml/reports/tuning/tuning.md)中的 seed 雜訊比較（驗證 PR-AUC 約 0.003–0.015）。

## 線上服務

服務 bundle 仍關閉所有歷史特徵，包括新的計數、客戶平均與客戶離散度特徵，因為 MVP 沒有線上特徵庫（scope S-9）。列特徵（`D` 正規化、M 旗標）與欄位選擇會保留，所以服務模型也能部分受益。後處理需要服務端保存每個鍵的分數累計，目前未上線。
