# 交接版變更記錄

## V6.1 評估補正（2026-12-14）

- 更正原文的分析單位為配對判斷；單段 threshold Accuracy／AP 不可直接對照 Table3。
- 新增 development OOF pair-ranking audit，以及新的差分 paired LR、內層 accuracy 選參、完整五折與 LOPO 入口。
- published reference、舊 OOF 診斷、新 paired refit 三種結果分開，原 50/52 維缺少時拒絕訓練。
- Notebook 新增配對結果與預設關閉的訓練區塊；新 run IDs／獨立 paired 指紋避免混用。
- 記錄舊目錄搜尋造成部分 holdout 前綴／標籤意外接觸，沒有最終測試計分；不再宣稱完全未見過。


## V6.0（2026-12-14）

- 將V1–V5探索程式整理成共用package，Notebook只呼叫同一套split／模型／metric／final gate，不另實作另一套標準。
- 固定11個模型ID，其中10個必要、B4可選；新增request/role-time proxy消融及MiniLM聯合frozen/finetuned匹配控制。
- 統一三seed、inner-only epoch選擇、effective batch16與FP32；保留原Word/E/R/S/DeBERTa快取與歷史分數。
- 新增版本指紋、atomic model/fold續跑與跨同學merge、候選採用規則、完整development refit/freeze、具名release與單次最終測試流程。
- 實際test資料不包含在包內；沒有實體化或評估。新neural完整GPU結果未產生。C組僅做工程smoke，不列為完整新效果。
- 完整V5與hard-case報告仍保留作研究脈絡；不以V6工程整理把舊探索變成確認性研究。

之後科學設定／特徵／資料／方法更動，新增版本與run_id，寫下變更原因和此前已看過的結果；不要覆蓋此版檔案後接續舊輸出。
