# 交接版變更記錄

## V9 最終統整與配對版一次性測試流程（2026-12-19）

- 新增 [FINAL.md](FINAL.md)：單一入口整理任務、資料、方法、開發集主表、消融、特徵效果、錯誤分析與限制，對應課程報告各節。
- 新增 `scripts/v9_final_analysis.py`（CPU、只讀既有 OOF 與開發集）及 `outputs/v9/`；新增 `scripts/v9_final_test.py` 與 `tests/test_v9.py`（凍結→CONSUMED→建立 127 對→5 方法→報表，拒絕重跑）。
- 新增 `.gitattributes`（LF）修正 Windows CRLF 造成的 SHA256 驗證失敗；新增 `setup_windows.ps1`。
- 2026-12-19 完成 full508 重訓（RTX 3060 Laptop，91 分鐘）與一次性測試：ArchA_Stack 79/127（62.2%），Brier 0.214；DeBERTa LoRA only 82/127（64.6%）；TF-IDF 76/127；結果在 `outputs/v9_final/`，`CONSUMED` 已寫入。

## V8 最終精簡版 `ArchA_Stack` 與多階段優化（2026-12-16）

- **V8.0（Stage 1，純 CPU）**：新增 [scripts/v8_tabular.py](../scripts/v8_tabular.py)，修補 103 對缺失 prompt 向量（改為訓練折均值填補與門控）、納入 V6 `DialogueProxy`（32 維）與跨輪升溫差值、對 1,536 維聯合語意做折內 PCA 降維，並建立 7 組內層分組 Log-Loss 調參＋零截距非負 L2 OOF Stacking（五折 `V8_Stack` 69.83% / Brier 0.2019；LOPO `V8_Ensemble` 70.47% / Brier 0.2019）。
- **V8.1（Stage 2，GPU）**：新增 [scripts/v8_targeted_nli.py](../scripts/v8_targeted_nli.py)，以本地 FP16 `DeBERTa-v3-base-mnli-fever-anli` 抽出 16 維 Targeted NLI（批評對象拆解、管理脈絡、合作／拒絕／升級／修復），將 `V8_Stack_Gated` 推升至五折 **70.91% / Brier 0.1988（SD 3.99%）**、LOPO **70.04% / Brier 0.1994**。
- **V8.2–V8.3（Stage 3–4，GPU 配對 LoRA ＋ 9 組融合）**：新增 [scripts/v8_pairwise_neural.py](../scripts/v8_pairwise_neural.py)（反對稱 Bradley-Terry Loss + RTX 3050 BF16 LoRA）與 [scripts/v8_fuse_all.py](../scripts/v8_fuse_all.py)；9 組融合 `V8_StackNeuralBlend` 達五折 **72.20%（335/464）/ Brier 0.1941**（對 `V7_C` 雙指標顯著更優），`V8_FullStack` 達最低 **Brier 0.1925**。
- **V8.4–V8.5（剪枝與精簡早停架構，最終定案 `ArchA_Stack`）**：依剪枝消融移除 ConvoKit、2018 舊毒性 API、ONNX、PCA 與 TF-IDF；新增 [scripts/v8_simple.py](../scripts/v8_simple.py) 與 [run_v8_simple.sh](../run_v8_simple.sh) 實作架構 A 與架構 C（`max_epochs=15`、`patience=4` 權重級早停、`K=3` 內折 Bagging × 2 seeds、緊湊 LoRA `r=4`、Label Smoothing 與 Temperature Scaling）。最終選定 **`ArchA_Stack`**（**70.47% / 327 對 / Brier 0.1983**；缺提示切片由 57.28% 躍升至 **69.90%**），並新增 [scripts/v8_export_archA.py](../scripts/v8_export_archA.py) 與 [run_v8_export_and_upload.sh](../run_v8_export_and_upload.sh) 供全量開發集重訓匯出並以 `HF_TOKEN` 上傳 Hugging Face Hub。
- 完整實驗紀錄與消融表見 [docs/V8.md](V8.md)；保留測試集仍維持封存未計分。

## V7 多組特徵融合與消融（2026-12-16）

- 比較機率平均（`Mean`）與四組等權縮放（`C`），於 464 對共同開發集建立五折與 LOPO 雙指標（Accuracy、Brier）基準與置換重要性分析；詳見 [docs/V7.md](V7.md)。

## V6.2 共同開發樣本 2018 方法重建（2026-12-15）

- 對齊 Cornell 新版 ZIP 的 464 對／425 頁共同開發樣本，重建 P50／P52 並與 ER24／ER24_JOINT 在 LOPO 與五折上同協議比較；詳見 [docs/OVERLAP.md](OVERLAP.md)。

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
