> **V6.2 更新**　[共同樣本比較](OVERLAP.md)已重建 464 對的 50／52 維方法。下文記錄 V6.1 的 508 對流程，完整 508 對特徵仍未取得。

# 2018 原文比較：評估補正與未完成項目

## 先修正研究結論

原先主表比較的是自建方法的 grouped-five-fold AP，不足以判斷是否超過原論文。把單段對話以 0.5 分類的 Accuracy 與原文 64.9% 對照，同樣不成立。

原文第 6 節與 Table 3 的任務是：給一組同頁面配對的正常／攻擊對話，從各自前兩則留言判斷哪一段會發生攻擊。官方 Notebook 實作為 `f(c1)-f(c0)`，標籤表示第一段是否為攻擊對話，使用 paired logistic regression。這與獨立判斷每一段是否為攻擊的任務不同。

- [原論文 PDF，第 8 頁 Table 3](https://aclanthology.org/P18-1125.pdf#page=8)
- [Cornell 官方 Prediction Notebook](https://github.com/CornellNLP/ConvoKit/blob/master/examples/conversations-gone-awry/Conversations_Gone_Awry_Prediction.ipynb)
- 核對的官方 Notebook Git blob：`7ed1960f93c69f8af7b497100ae750cfffe2760b`。官方本身註明 parser／套件／實作更新會偏離 2018 分數。

## 三種結果必須分表

| 類型 | 分析單位／方法 | 可以回答什麼 |
| --- | --- | --- |
| 既有部署預警 | 各段對話獨立分類；AP、R20、0.5 Accuracy | 新特徵是否改善獨立風險預測 |
| 已有 OOF 的配對排序診斷 | 比較同 pair 兩段的攻擊機率；較高者獲勝，同分計 0.5 | 同一批舊模型能否把配對攻擊段排在正常段之前 |
| 新的 paired-classifier 實驗 | 先對配對特徵做差，再以 paired labels 訓練；pooled pair Accuracy | 在配對任務下重新公平比較不同特徵 |

第二種不會重新訓練，不能冒稱第三種。第三種用 development 的 508 pairs；即使跑 LOPO，也不是原文全量 635 pairs 的精確復現。

原文 Table 3 的完整語用模型是 38 維禮貌＋12 維 prompt distance，Accuracy 61.6%；加兩個 toxicity 分數是 64.9%。**repo 的 ER24 不是這 50 維原方法，外部 NLI 或情緒 encoder 也不能冒充它。**原文數字另存 `references/paper2018_table3.csv`，只作 published reference，不填成 reproduced baseline。

## 新增的可執行流程

```bash
# 只重新計算舊 development OOF 的配對排序，不重訓、不讀測試
PYTHONPATH=src python -m cga_pipeline.paper2018 audit-oof

# 同一流程也能讀日後完整的五折獨立模型預測
PYTHONPATH=src python -m cga_pipeline.paper2018 audit-oof \
  --predictions outputs/development_v6_1/all_predictions.csv \
  --output outputs/pair_diagnostic_new

# 新 paired-classifier：development 五折、內層 accuracy 選參
PYTHONPATH=src python -m cga_pipeline.paper2018 run --mode grouped5 \
  --run paired_dev_grouped5_v1 --enable-training \
  --models PAIR_TFIDF5000 PAIR_ER24 PAIR_ER24_IND PAIR_ER24_JOINT

# development LOPO：460 個頁面／508 pairs；預設未執行
PYTHONPATH=src python -m cga_pipeline.paper2018 run --mode lopo \
  --run paired_dev_lopo_v1 --enable-training --models PAIR_PRAGMATIC50
```

不加 `--enable-training` 會直接回傳 SKIPPED，且不讀資料。支援 `--folds 0 1` 只做工程 smoke；summary 必須標示 `complete_development=False`，不能當完整效果。

新 paired LR 的固定設定在 `configs/paper2018_protocol.json`：StandardScaler、SelectPercentile 的 10–100%、C 的 1e-4–1e3、liblinear、內層三折以 Accuracy 選參。主要對照官方 demo 的預設三折 StratifiedKFold，沒有改成依外折結果選參。此內層不是 page-grouped；與既有 grouped 內層的預警實驗不同，必須揭露。所有外折仍隔離 page／pair／connected group；如未來資料使 LOPO 違反 connected group 隔離，程式拒絕執行。

Accuracy 為所有 OOF pairs 的正確比例，不能對 LOPO 每頁 Accuracy 不加權平均。每個 pair 只測一次。pair orientation 依 pair_id 排序後交替，保持 254／254 平衡；官方舊程式從 set 取得順序，可能不穩定，因此不保證逐筆重現其隨機排列。保留此差異，不調 orientation 追分。

`PAIR_TFIDF5000` 是明確註記的詞袋近似對照：train-only TF-IDF、unigram、最多 5000 詞；原 Table 3 沒有完整記錄詞袋細節，所以不聲稱精確重現 56.7%。稀疏特徵使用不中心化的 scaler。ER／Ind／Joint 都是新特徵的 paired LR 適配，不等於 V5 原來的 Word 融合系統。

## 原方法特徵：目前仍缺少，程式會明確拒絕

`PAIR_PRAGMATIC50` 須先準備 `cache/paper2018_pragmatic50.npz`，以及同名 `.meta.json`。格式：

- NPZ：`conversation_id`（恰好 1016 個 development IDs）、`features`（1016×50）、`feature_names`（50 個）。不能混入任何 test IDs。
- JSON：實際檔案 `sha256`、`first_two_only: true`、`extractor_provenance`、`prompt_pretraining_excludes_cga: true`。
- provenance 須記 ConvoKit／parser／模型版本、19 個禮貌策略每則各一組、六種 prompt distances 每則各一組，以及 prompt model 的背景訓練來源／revision。維持原 comment IDs 對齊，不能把未來留言向量混入開頭特徵。
- PromptTypes 必須在與 CGA 不重疊的背景 Wikipedia corpus 訓練。不能為了湊 50 維，把 ER24 補零、或在所有 CGA 對話上重新學 prompt model。

52 維版本另需 `cache/paper2018_toxicity_pragmatic52.npz`／`.meta.json`，並記 `toxicity_source_provenance`。目前 Perspective API 的新分數不等同 2018 模型；不可隱藏版本差異或無授權將對話送往 API。

這兩個原方法 feature banks **尚未包含／產生**。LOPO evaluator 已實作，原 baseline 的前置特徵重現仍未完成。缺少它們會在訓練前報錯，絕不回退到 proxy。Notebook 的相關訓練區塊預設 False。

## 何時才能說超過 2018？

1. 在同一 development population、同一 paired task、同一 outer folds 和同樣選參規則，實際重跑原 50 維／52 維方法與新方法，保存完整 OOF 與配對差值。這可支持「在我們的固定評估設定下優於重現的原方法」。
2. 若要直接與原文 61.6%／64.9% 數字對照，須另外核准全量 1270／635 pairs 的 benchmark 流程，對齊資料、前處理、特徵與 LOPO，並揭露官方新版相對原年的差異。不能從 development-only 結果直接相減。
3. 目前已有的 254 段保留集不能默默併入訓練或 LOPO。另見 [DATA_ACCESS_LOG.md](DATA_ACCESS_LOG.md)：存在一次部分意外接觸，尚未算分；不能再宣稱完全未見過。

先前的 AP +5.36 個百分點，只表示相對自建 Word baseline 的開發集排序改善；既有 66.93% 配對排序診斷也不證明已超越原文 64.9%。
