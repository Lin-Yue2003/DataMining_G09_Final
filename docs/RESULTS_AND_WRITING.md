# 結果表與文章用語規範

> V6.1 補正：本文件原有 AP／R20／單段 Accuracy 規則屬於獨立預警實驗，不能證明優於 2018。原論文的 paired-classifier 與 LOPO 對照改由 `configs/paper2018_protocol.json` 及 [PAPER2018_COMPARISON.md](PAPER2018_COMPARISON.md) 定義。原 50/52 維特徵尚未重現。保留集資訊狀態另見 [DATA_ACCESS_LOG.md](DATA_ACCESS_LOG.md)。


## 固定輸出

每個run保留run.json（protocol/code/data/model-source指紋）、lr/neural_environment.json、每model/fold atomic JSON checkpoint、衍生OOF CSV、inner tuning／learning curves、summary及paired comparisons。不能只交一張最高分截圖。

OOF schema：model、fold、conversation_id、group_id、pair_id、y、score、partition。score皆為sigmoid／LR正例機率；目前不含SVM margin。每主模型完整1016筆，每ID恰好一筆，只由當折training擬合後產生。neural另保留各seed ID，主ID為三seed機率平均，不是三seed AP平均。

主表：model、AP_mean、AP_std、ROC_AUC_mean、recall_at_20pct_mean、precision_at_20pct_mean、accuracy_mean、macro_F1_mean、Brier_mean、合計TP／reviewed、completed_folds、complete_1016。部分fold只能標smoke／partial；不得和完整五折混成主結論。

AP_mean是五折AP平均；AP_std是五折sample std。bootstrap區間是配對差值的固定OOF group重抽區間，不能用AP_std直接除sqrt(5)冒充已涵蓋調參的信賴區間。若報pooled AP、配對排序、長度切片或更多輪，另列診斷表，不能替代主指標。

## 預先固定比較

- C1/C2/C3各對B1R，檢查新proxy收益；C3對C1/C2檢查組合，不假設效果可相加。
- N1對N0檢查同encoder的task adaptation；同時對B2/B3檢查是否改善既有系統。不得只報最佳seed。
- 全新候選對B2主對照，同時看AP與R20／合計TP；依selection規則決定是否進final panel，不根據test挑選。
- 歷史B0/B1/B2/B3逐筆對照references，max absolute score difference<1e-8才認定重現；新硬體／套件若不同須記偏差，不能默認同一結果。

## 可寫的進度

- 「既有開發實驗中，E/R相對Word-LR有增益；V5最高AP達0.6490，但對V4增益尚未確認，R20也未改善。」
- 「hard-case檢視發現具體資訊丟失與語用／角色解讀問題，產生新假說。」
- 「V6提出請求／角色詞彙proxy與同encoder聯合微調的固定比較；工程驗證通過，完整新微調效果仍待實驗。」

## 不能寫成已證明

- AP .649不是accuracy 64.9%；不能與2018 paper的LOPO accuracy直接相減。
- 原文26維proxy不是完整原論文50/52維方法復現；本V6主對照採Word與既有強模型，沒有偷換原論文方法名稱。
- AI複核不是人類標註準確率；9個極端例子的類型比例不是全資料盛行率；來源verified標記也不代表可從已缺失片段重建原意。
- 「模型漏判」不能推出「前兩輪完全不可預測」；沒有做Bayes上限估計。
- Balanced paired corpus的P20/Brier不是一般平台自然盛行率下的部署precision或校準保證。
- 未開最終test之前，不得寫「test提升」；開test後不能以最佳測試版本替換預先凍結champion。

## 分工模板

資料／規範負責人維護固定split與protocol版本；CPU實驗負責人跑B與C；GPU負責人跑全部N0/N1 seeds；分析負責人讀OOF與誤差；測試保管員獨立保管sealed資料並在具體freeze審閱後執行。角色可兼任，不在程式內假定同學姓名。

每人用不同run_id與互不重疊model IDs。交付時附run.json、完整checkpoint資料夾與軟硬體環境，不只summary.csv。merge拒絕不同指紋、環境或同model/fold不同內容。不能因某人缺GPU就靜默略過N1；若需縮小campaign，先另立protocol版本、記錄原因與當時已知結果，再跑該版本，不能沿用原campaign已完成的名義。
