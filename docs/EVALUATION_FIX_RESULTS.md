> **V6.2 更新**　[共同樣本比較](OVERLAP.md)已重建 464 對的 50／52 維方法。下文記錄 V6.1 的 508 對流程，完整 508 對特徵仍未取得。

# 評估補正實測（2026-12-14）

## 發現與更正

舊結果主表衡量獨立對話的 AP／R20，無法直接回答是否超過 2018。原文及官方 demo 的分類單位是配對特徵差。單段 threshold Accuracy 約 60.35% 不能和原文 64.9% 直接比較；反過來，新的配對排序診斷 66.93% 也不能冒稱原文已被超過。

## 舊五折 OOF 重新計分：只有診斷，沒有重新訓練

資料：1016 段 development＝508 pairs；同 pair 兩段都來自同一外折 validation。

| 已有獨立模型 | 配對排序正確率 | 答對 pairs |
| --- | ---: | ---: |
| Word-LR | 59.06% | 300/508 |
| Word＋情緒／關係 | 63.19% | 321/508 |
| V4-S＋ER | 64.17% | 326/508 |
| V5 ER＋獨立 encoder 融合 | 66.93% | 340/508 |
| V5 ER＋聯合 encoder 融合 | 65.94% | 335/508 |

V5 獨立融合比 Word 多答對 40 組（+7.87 個百分點），固定 OOF 群組 bootstrap 95% 差值區間約 [+3.08, +12.73] 個百分點。相對 V4 多 14 組（+2.76 個百分點），區間約 [−0.79, +6.52]，仍跨零。這些區間未涵蓋重訓或方法搜尋，且不是原文 paired LR 的比較。

原始完整輸出：`outputs/pair_diagnostic_v1/`。

## 新 paired LR：完整 development 五折實測

這次真的訓練了配對差分 LR，超參數在各外折訓練集內以三折 Accuracy 選擇。每個方法完整 5 折／508 pairs；不是把舊 score 換個計分名稱。

| 新配對模型 | 特徵 | 配對分類 Accuracy | 答對 pairs |
| --- | --- | ---: | ---: |
| PAIR_TFIDF5000 | train-only unigram TF-IDF，5000 詞上限 | 56.50% | 287/508 |
| PAIR_ER24 | 凍結情緒／關係 24 維 | 63.58% | 323/508 |
| PAIR_ER24_IND | ER24＋獨立 encoder 表示 | 59.45% | 302/508 |
| PAIR_ER24_JOINT | ER24＋聯合 encoder 表示 | 64.96% | 330/508 |

這些都不是原 50/52 維方法；Ind/Joint 版本也沒有 V5 的 Word 融合支路，不能當成同一系統重現。最高的 64.96% 和原文 64.9% 看似接近，但 population／fold／特徵不一致，不能宣稱超越。表中所有設定都保留，沒有只挑最高版本。

原始完整輸出（含逐 pair 預測、選參 checkpoint、固定預測配對區間）：`outputs/paired_dev_grouped5_v1/`。

## LOPO 與原方法的完成狀態

- 已建立 460 頁的 development LOPO split，所有 split 的 page／pair／connected group 隔離均通過測試。
- `PAIR_ER24` 實際執行過 LOPO fold0，僅 1 個 pair；summary 明確 `complete_development=False`，只算工程檢查，沒有把單折數字當效果。
- 原文 50 維與 52 維 feature bank 尚未準備；預設原 baseline 執行會在訓練前報缺少特徵，不會用 ER proxy 替代。特徵來源需求與指令見 `docs/PAPER2018_COMPARISON.md`。
- 完整 development LOPO 尚未跑；原文全量 635 pairs 的 benchmark 也未啟用。
- 目前只能說「相對自建對照有改善」，不能說「已優於原論文」。同協議原方法重現及新方法比較仍是必要的下一個里程碑。

## 工程驗證與資料限制

20 項測試中 18 項通過、2 項可選 neural 測試因未裝 Torch／Transformers 而跳過。新增檢查涵蓋 pair orientation／差分方向、頁面隔離、同分處理、train-only 詞彙、停用開關無 I/O、原特徵缺少即拒絕、相同預測 bootstrap 差值為零。Notebook 18 個程式區塊已以 IPython in-process 順序執行，並非 Colab／GPU 完整實驗。

本次新增的所有數值只使用 development。舊目錄搜尋事件意外顯示部分保留集文字／標籤，沒有對它算分；完整資訊狀態及限制見 `docs/DATA_ACCESS_LOG.md`。GitHub 仍不含 sealed holdout 或原始全量語料。
