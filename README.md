# 從前兩則留言預測人身攻擊｜Conversations Gone Awry 2018

**只看兩則尚未出現人身攻擊的留言，能否及早找出後續會發生攻擊的對話？** 本版聚焦同頁兩串討論的優先審查，舊版的單串預警保留為延伸實驗。

## V8｜精簡化最終候選 `ArchA_Stack` 與端到端配對優化

在 V7 基礎上，V8 歷經多階段開發（V8.0 多組 OOF Stacking → V8.1 本地 Targeted NLI → V8.2–V8.3 配對 LoRA 神經網路與 9 組融合 → V8.4 剪枝消融 → V8.5 精簡早停架構），最終選定 **`ArchA_Stack`** 作為兼顧效能、泛化穩定與零外部依賴的正式候選版本。

**`ArchA_Stack` 架構極簡化**：徹底移除 ConvoKit（禮貌／提示距離）、2018 舊毒性 API、ONNX 抽取器、PCA、TF-IDF 與缺失門控，只保留 **1 個純文字配對排序神經網路**（`DeBERTa-v3-small` + LoRA `r=4`，Bradley-Terry 反對稱 Loss，`K=3` 頁面分組內折 Bagging × 2 seeds 權重級早停＋溫度校準）與 **32 條純 Python 正則規則（`DialogueProxy`）**，再以 2 個非負零截距權重融合，全程滿足嚴格左右反對稱性，且可直接套用至完整 508 對開發集與 127 對保留集。

**表 0　V8 關鍵版本與 V7 基準比較（共同開發集 464 對，固定頁面五折）。** 完整 V8.0–V8.5 演進、LOPO 數據、95% Bootstrap 區間與泛化曲線詳見 [V8 完整開發紀錄](docs/V8.md)。

| 版本／模型 | 系統複雜度與外部依賴 | 答對 / 464 | 五折正確率 ↑ | 五折 Brier ↓ | 缺提示切片 (103對) ↑ |
|---|---|---:|---:|---:|---:|
| V6.2 `P52`（2018 重建） | ConvoKit 50 + Toxic 2 | 297 | 64.01% | 0.2277 | 59.22% |
| V7 `V7_C`（四組等權） | 4 組共 1,612 維 | 316 | 68.10% | 0.2093 | 57.28% |
| V7 `V7_Mean`（機率平均） | P52 + ER24_JOINT | 319 | 68.75% | 0.2169 | 56.31% |
| V8.1 `V8_Stack_Gated`（+Targeted NLI） | 8 組（+本地 NLI；LOPO 70.04% / 0.1994） | 329 | 70.91% | 0.1988 | 66.99% |
| V8.3 `V8_FullStack`（9 組完整版） | 8 組表格 + NLI + 神經 Stacking | 328 | 70.69% | **0.1925** | 67.96% |
| V8.3 `V8_StackNeuralBlend`（9 組融合） | 50% V8.1 + 50% V8.2（對 V7_C +4.09 pp 顯著） | **335** | **72.20%** | 0.1941 | **70.87%** |
| V8.5 `ArchC_Unified`（單一端到端） | 1 個融合 32 Regex 殘差頭的早停 LoRA | 324 | 69.83% | 0.1975 | 69.90% |
| **V8.5 `ArchA_Stack`（最終選定）** | **1 個早停 LoRA + 32 條 Regex（零外部特徵）** | **327** | **70.47%** | **0.1983** | **69.90%** |

[V8 完整演進與消融報告](docs/V8.md) · [變更紀錄](docs/CHANGELOG.md) · [V8 結果目錄](outputs/v8/) · [完整流程腳本](run_v8_experiments.sh) · [精簡版訓練腳本](run_v8_simple.sh) · [權重匯出與 HF 上傳腳本](run_v8_export_and_upload.sh)

```bash
# 1. 安裝環境（Python 3.12 + PyTorch CUDA 12.4 + LoRA 依賴）並跑單元測試
./run_v8_experiments.sh --setup --stage setup

# 2. 重跑最終精簡架構 Arch A & Arch C（RTX 3050 4GB VRAM 安全）
./run_v8_simple.sh --offline

# 3. 於完整開發集重訓 ArchA_Stack 並使用 HF_TOKEN 上傳權重至 Hugging Face Hub
export HF_TOKEN="hf_your_token_here"
./run_v8_export_and_upload.sh --hf-repo cga-2018-archA-stack
```

目前全為開發集驗證，254 段（127 對）保留集仍封存未計分。

## V7｜融合後，版主能否更常優先選對討論串？

上一版出現大量互補錯誤。這次比較兩種方法。**機率平均**讓 2018 重建版和 V6.2 聯合語意模型各投半票。**四組等權**先將語用、毒性、情緒與回應、聯合語意分組，再按組內維度縮放，減少 1,536 維語意向量對只有兩欄的毒性訊號的壓制。各組在輸入時有相近總變異，最終係數由模型學習。

**表 1　共同開發集 464 對的逐對正確率與機率誤差。** 每一欄都使用相同資料與外折。正確率達 65% 是進入人工試用評估的探索性門檻。Brier 是機率均方誤差，越低越好。固定機率 0.5 時平手選右，因左右各 232 對，兩種切分都正好答對一半。

| 方法 | 五折正確率 ↑ | 五折 Brier ↓ | 留一頁正確率 ↑ | 留一頁 Brier ↓ |
|---|---:|---:|---:|---:|
| 固定機率 0.5 | 50.00% | 0.2500 | 50.00% | 0.2500 |
| 回覆毒性規則 | 56.25% | 0.2422 | 56.25% | 0.2422 |
| 隨機森林 | 63.36% | 0.2267 | 61.85% | 0.2297 |
| 2018 語用＋毒性重建 | 64.01% | 0.2277 | 59.91% | 0.2296 |
| V6.2 情緒、互動與語意 | 64.22% | 0.2275 | 66.38% | 0.2235 |
| V7 機率平均 | 68.75% | 0.2169 | 68.97% | 0.2161 |
| A 全部欄位 | 65.09% | 0.2197 | 67.89% | 0.2168 |
| B 相關前 76 欄 | 65.30% | 0.2163 | 68.75% | 0.2069 |
| V7 C 四組等權 | 68.10% | 0.2093 | 69.83% | 0.2056 |

**如何解讀表 1**　四組等權在留一頁答對 324 對，比 V6.2 多 16 對。五折答對 316 對，多 18 對。兩種融合均通過正確率門檻。機率平均在五折多答對 3 對，四組等權在兩種切分的 Brier 都較低。建議以四組等權為下一階段候選，保留機率平均作對照。相對 V6.2 的正確率增益區間仍包含零。

**表 2　五折特徵消融，平均 ± 樣本標準差。** 固定同一邏輯迴歸和超參數，只改欄位與縮放。表 1 每對等權，表 2 每折等權。

| 表示 | 欄數 | 五折平均正確率 ± SD | 五折平均 Brier ± SD |
|---|---:|---:|---:|
| A 全部欄位 | 1612 | 65.20 ± 3.37% | 0.2195 ± 0.0115 |
| B 相關前 76 欄 | 76 | 65.30 ± 3.51% | 0.2162 ± 0.0204 |
| V7 C 四組等權 | 1612 | 68.25 ± 6.25% | 0.2087 ± 0.0225 |

表 2 的 C 平均值較高，折間波動也較大。相對 A，五折提示向量完整的 361 對從 67.04% 提升到 71.19%，缺向量的 103 對從 58.25% 降到 57.28%。下輪應檢驗缺失指標與缺少提示時的替代權重。

[作業 §3–8 實驗說明、配對區間與三個誤判](docs/V7.md) · [五折結果](outputs/v7/grouped5/) · [留一頁結果](outputs/v7/lopo/) · [全部特徵重要性](outputs/v7/effects.csv) · [Notebook](CGA_2018_Experiment_V6.ipynb)

目前全為開發集分析。保留集仍未計分，尚未完成作業要求的一次性最終測試及測試案例分析。舊流程的 AP、配對正確率和原論文公布值必須分表。

## 2018 方法重現與比較（V6.2）

在 464 對共同開發樣本上，**聯合語意模型在留一頁驗證比 52 維重現版多答對 30 對，五折只多答對 1 對**。提升幅度對切分敏感。完整流程、重跑指令與限制見[實驗說明](docs/OVERLAP.md)。

| 配對模型 | 留一頁驗證（425 頁） | 固定五折 |
|---|---:|---:|
| 2018 語用特徵 P50 | 267／464（57.54%） | 272／464（58.62%） |
| 2018 語用＋毒性 P52 | 278／464（59.91%） | 297／464（64.01%） |
| 情緒＋回應關係 ER24 | 290／464（62.50%） | 295／464（63.58%） |
| 情緒＋回應關係＋聯合語意 ER24_JOINT | 308／464（66.38%） | 298／464（64.22%） |

以未四捨五入的比例計算，ER24_JOINT 相對 P52 在留一頁驗證提升 **6.47 個百分點**（頁面配對 bootstrap 95% 區間 +0.65 至 +12.24），五折提升 **0.22 個百分點**（−5.86 至 +6.22）。留一頁時，新模型修正 108 對，另有 78 對原本答對卻改錯。五折時分別為 97 與 96 對。兩種切分同時改變訓練量、頁面組合和內折選參，現有結果無法拆分各因素的影響。

這是共同樣本上的方法重建。原論文 635 對的 64.9% 不能直接拿來相減。仍有 44 對開發樣本無法完整對齊，背景提示模型及毒性分數的歷史版本也無法完全核實。保留集未計分，先前部分意外接觸的限制仍適用。

## 歷史評估更正（V6.1）

**原文 Table 3 是配對特徵差＋paired Logistic Regression＋leave-one-page-out Accuracy，不能拿我們單段對話的 0.5 Accuracy 或 AP 直接對照。**先前結果僅能支持相對自建 baseline 的改善，尚未證明超過 2018。

- 新增 [2018 評估補正與原方法缺口](docs/PAPER2018_COMPARISON.md)、`configs/paper2018_protocol.json` 和 `cga_pipeline.paper2018`。
- 完整 508 對的 50／52 維資料仍缺少，V6.2 另提供 464 對的共同樣本；程式會拒絕用 ER24 假冒原方法。published 61.6%／64.9% 與 reproduced results 分開列。
- Notebook 新增舊 OOF 的配對排序診斷，及預設關閉的新 paired LR／development LOPO 區塊。獨立預警仍保留 AP／R20，兩種研究問題分表。
- 有一次舊檔搜尋意外顯示部分保留集前綴與標籤；**未算分，仍禁止模型流程存取**。見 [資料存取紀錄](docs/DATA_ACCESS_LOG.md)，不可再稱研究者完全未見過。
- 程式指紋已變更，原 V6 跑完的結果只作歷史參考；新預警 run 使用 `development_v6_1`，不可續寫舊 checkpoint。新 paired runs 有獨立協議／模式／指紋。

## Repo 快速入口

- [資料下載與版本校驗](docs/DATASET.md)：原始 2018 來源、SHA256、development 與測試保管員流程。
- [環境安裝](docs/ENVIRONMENTS.md)：CPU LR、GPU 微調、CPU 工程檢查、Colab。
- [統一實驗規範](docs/EXPERIMENT_PROTOCOL.md)：切分、選參、指標、採用門檻與一次性測試。
- [文章撰寫與結果規範](docs/RESULTS_AND_WRITING.md)。
- [Notebook](CGA_2018_Experiment_V6.ipynb)：所有訓練／測試開關預設關閉。

```bash
git clone https://github.com/Lin-Yue2003/DataMining_G09_Final.git
cd DataMining_G09_Final
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt -r requirements-dev.txt
python scripts/assemble_cache.py
PYTHONPATH=src python -m cga_pipeline.cli verify
python -m unittest discover -s tests -v
```

repo 已包含 development 資料與約 15 MB 的固定特徵快取（兩個 binary parts；Notebook 自動還原，CLI 先執行 `scripts/assemble_cache.py`，SHA256 必須與原始快取完全一致）；一般開發不需下載含測試集的原始全量 JSON。完整實驗請沿用下列固定設定。歷史報告在 `docs/history/`；各版本的分數與驗證紀錄已保留，正式入口統一使用 V6。

## 目前研究進度

任務固定：只讀前兩則非標題留言，預測之後是否出現原資料標註的人身攻擊。原始ACL2018 paired版本共1270段，development 1016段、508正例／508負例；最後254段封存。所有既有版本採相同page／pair／重複前綴連通群組的五外折、三內折CV。

AP 衡量整份風險排序。每遇到一段正例，就計算從榜首到該位置的正例比例，再對所有正例取平均。例如只有兩段正例，排在第 1 和第 4 名，AP 就是 (1/1 + 2/4) ÷ 2 = 0.75。Recall@20% 則看每折只查前 20% 時，能找到該折多少比例的正例。兩項都先逐折算再平均，最後一欄才是五折加總。

| 已完成設定 | 五折平均AP | Recall@20% | 檢查205段找到的正例 |
| --- | ---: | ---: | ---: |
| V1 詞彙＋邏輯斯迴歸 | 0.5954 | 0.2519 | 128 |
| V2 詞彙＋MiniLM 語意向量 | 0.6262 | 0.2579 | 131 |
| V3 詞彙＋情緒＋回應關係 | 0.6383 | 0.2755 | 140 |
| V4 詞彙＋語意＋情緒＋回應關係 | 0.6420 | 0.2775 | 141 |
| V5：E/R＋較深的獨立編碼表示 | 0.6490 | 0.2736 | 139 |
| V5：E/R＋較深的聯合編碼表示 | 0.6423 | 0.2716 | 138 |

同樣檢查 205 段，V4 找到 141 段，比 V1 多 13 段，比 V5 獨立編碼多 2 段。V5最高AP對V4的增益區間跨零，前20%召回也略低，尚無全面更好的版本。V4的Tiny微調沒有超過既有系統；V5較深encoder「單獨」比較中，聯合編碼AP 0.6084、獨立0.5775，但融合收益未直接疊加。完整歷史表在`references/`，不是V6新實驗。

診斷已發現：舊R選句會漏掉核心問題／建議；一般NLI轉成對話關係提示後有不符合預期的短例；有些hard cases含缺失連結／外部指涉、合理管理通知、間接回應。這些是待驗證機制，不是已證明的錯誤原因。AI輔助複核不是獨立人類gold；保留原標籤、不因模型答錯刪例。資料與案例報告在`docs/`、`diagnostics/`。

## 從 V1 到 V6，模型怎麼讀一段對話？

以下用一組自編例子說明各版能看到的線索。兩則留言都沒有標註攻擊，模型要預測第三則起是否會出現人身攻擊。例子沒有真實標籤，也沒有代入模型計分。

> A 英文原句「Could you provide a source for that change?」  
> A 想知道這次修改的依據。  
> B 英文原句「Thanks, but see the talk page. I won't discuss this again.」  
> B 先道謝，再請對方看討論頁，最後表示不願再談。

### V1｜只靠用詞能預測多少？

先把兩則留言依序接起來，中間放 `TURNBREAK` 標記。用詞頻與逆文件頻率（TF-IDF）把單字和相鄰雙詞轉成數值，讓到處都出現的詞權重較低。現行重現版保留至少出現在兩份訓練文件的詞或詞組，上限 12,000 項。邏輯斯迴歸（Logistic Regression，LR）從訓練標籤學習各項權重，再為每段新對話打分。

例如 `thanks` 和 `talk page` 會分別提供線索。模型沒有專門的欄位表示「B 是否回應了 A 索取來源的要求」。兩則一起讀的平均精確率（Average Precision，AP）為 0.5954，只讀第二則為 0.5829，加入字元片段為 0.5936。因此後續保留兩則的詞彙模型作為共同基準。

### V2｜換種說法，能否辨認相近的意思？

如果 A 把「provide a source」換成「cite a reference」，兩句的用詞不同，目的卻很接近。我們用預訓練語言模型 MiniLM 分別把兩則留言轉成 384 維向量。保留兩個向量、逐維絕對差、逐維乘積與一個餘弦相似度，共 1,537 維。前兩項保留誰說了什麼，後三項讓分類器直接取得兩則的差異與相似程度。

將語意特徵乘上候選權重，再和詞彙特徵串接，交給同一個邏輯斯迴歸模型。內層交叉驗證比較 3 組權重與 3 個正則化參數的 9 種組合。MiniLM 的參數全程固定。`Weighted` 指的是特徵區塊的相對權重。

本輪共比較 34 個設定，也試過語用規則、情感分類和自然語言推論。詞彙加 MiniLM 在主切分的 AP 提高 0.0308，但改用另外兩組切分後，增幅分別為 +0.0133 和 −0.0041。這讓我們接著追問，哪些具體的對話線索有助於排序？

### V3｜把情緒、回應方式和談論對象拆開測試

B 同時道謝又拒絕繼續談。若整則留言只有一個情感分數，這兩個訊號可能混在一起。我們先切句與轉折子句，每則最多選開頭、結尾和一個顯著的中間子句，再抽取下列特徵。自然語言推論（Natural Language Inference，NLI）模型會給一個分數，表示文字對指定敘述的支持程度。

| 模組 | 如何計算 | 想辨認的線索 |
| --- | --- | --- |
| L 詞彙 | 沿用 V1 的單字和雙詞 | 實際出現的措辭 |
| S 語意 | 串接兩則 MiniLM 向量，共 768 維 | 各自的內容，省去 V2 的差與乘積等項目 |
| A 語用行為 | 每則對 5 個推論假說取子句平均及最大分數，共 20 維 | 請求、反駁、指責、承認、修復 |
| E 情緒表達 | 將 GoEmotions 標籤分成不滿、反對、好奇、感謝四組，每個子句取組內最高分，再逐則取平均與最大值，共 16 維 | 保留整體語氣和局部強烈表達 |
| T 評價對象 | 每則對 3 個推論假說取平均及最大值，共 12 維 | 評論的是證據、行為或對方能力 |
| R 回應關係 | 對兩則合在一起的內容評估 7 個假說，另加語意餘弦相似度，共 8 維 | 回答、同意、挑戰、轉向批評個人、提出解法、先認同再反對、迴避 |
| X 交互作用 | 上游模組齊全時加入 12 個預先指定的乘積 | 兩種訊號同時出現是否有額外資訊 |

在 36 個設定中，透過加入或移除模組比較效果。詞彙加情緒的 AP 為 0.6324，再加回應關係達 0.6383。後文的 **E/R 融合模型始終保留詞彙**，另外把 16 維情緒與 8 維關係特徵標準化後加權串接。相對 V2 最佳設定，AP 增加 0.0122，配對重抽區間為 [−0.0186, +0.0438]，仍包含零。

### V4｜逐一檢查三個可能限制

| 待驗證的問題 | 改了什麼 | 觀察結果 |
| --- | --- | --- |
| 語意能補足情緒與回應關係嗎？ | 保留詞彙，內層一起選語意權重（0、0.25、1、4）和情緒與關係權重（0.05、0.2、1） | 五折有兩折選擇關閉語意，另外三折選 0.25。AP 達 0.6420，固定預算多找到 1 段正例 |
| 選句或合併情緒類別會漏掉線索嗎？ | 分別測試保留 28 類標籤和擴大子句覆蓋範圍 | 恢復細分類別的增益很小，將完整內容簡單聚合也未超過原設定 |
| 讓語言模型跟著任務學習有效嗎？ | 用小型 Tiny 模型分開編碼兩則留言，比較只訓練分類層與連編碼器一起更新 | 兩個隨機種子的預測平均後，AP 從 0.5411 提高到 0.5628，仍低於 V1 |

V4 報告的 `Sjoint` 指**一起選特徵權重**。兩則留言仍各自編碼。這個版本在 V6 稱為 `B2_SER`，用來衡量相同審查量下能找出多少正例。

### V5｜讓第二則在編碼時就看見第一則

換用固定的 DeBERTa 編碼器，兩種讀法保留相同文字，合計最多 509 個內容詞元。超長時先從較長的一則尾端刪減。

- **獨立編碼（Independent）** 分兩次送入模型。B 的「this」只能根據 B 自己的內容形成表示，等兩則都編碼完才比較。
- **聯合編碼（Joint）** 把 A、B 以分隔符串成一個序列。模型處理「this」時可以參照 A 的「source」和「change」。這代表模型有機會利用上下文，實際指涉是否正確仍需另外驗證。

兩種讀法都將每則的內容詞元向量取平均，再將向量長度正規化為 1。把兩個 384 維向量、逐維絕對差和乘積串成 1,536 維。先單獨訓練分類器，再分別加入採用較強正則化候選的詞彙、情緒與回應關係模型。

| 讀法 | 只用編碼器特徵的 AP | 融合後的 AP |
| --- | ---: | ---: |
| 獨立編碼 | 0.5775 | **0.6490** |
| 聯合編碼 | **0.6084** | 0.6423 |

只調整正則化的對照已達 0.6399。聯合編碼單獨使用時較好，融合後排名反轉。要判斷新特徵能補充多少資訊，應與相同設定的融合對照比較。獨立編碼融合相對 V4 的 AP 差為 +0.0071，配對重抽區間 [−0.0105, +0.0248]。

### V6｜針對漏掉的回應線索，分兩條路驗證

**第一條路用文字規則補充既有特徵。** 選句可能漏掉請求，提到過去的攻擊也可能只是管理通知。因此規則直接讀取兩則原文。三組實驗都和使用相同正則化搜尋範圍的 `B1R_RegER` 比較，避免把擴大調參範圍帶來的改善算在新特徵上。

- **C1 請求與回應** 加入 16 維。例句中 A 的 `could you` 命中請求，B 的 `see the` 命中轉介，`won't` 命中拒絕。因此「請求 × 拒絕」為 1。另計算兩則不重複詞集合的交集大小除以聯集大小，衡量用詞重疊。
- **C2 管理與時間** 每則 8 維。檢查管理用語、過去事件、攻擊字眼、第二人稱比例、引述、處分，以及管理或過去事件與攻擊字眼的共現。例如「You were previously warned about personal attacks」會命中過去事件和攻擊字眼。這些標記無法確認作者身分。
- **C3 合併規則** 同時加入上述 32 維，檢查兩組訊號能否互補。三組都保留詞彙、情緒與回應關係。

**第二條路檢驗任務微調。** 改用 MiniLM 聯合編碼，沿用 V5 的逐則平均、正規化、差與乘積。N0 固定編碼器，只讓最後的分類層學習。N1 讓預測誤差也回傳到編碼器，更新文字表示。兩組使用相同輸入、分類層和初始隨機種子，內層選訓練輪數，最後平均三次訓練的預測機率。這組配對才直接回答微調是否有幫助。**目前尚無完整 V6 成績。**

### 從程式追到結果

- [歷史報告](docs/history/)保留 V1 基準與 V2 至 V4 的探索細節。[模型總表](references/all_model_summary.csv)與[配對差異](references/paired_comparisons.csv)可核對 V5 和歷史代表設定。下方指令用於 V6 註冊模型，未涵蓋所有歷史變體。
- [固定特徵抽取](src/cga_pipeline/extractors.py)負責選句、情緒、推論與編碼。[文字規則](src/cga_pipeline/features.py)定義 C1 和 C2。[特徵融合](src/cga_pipeline/models.py)組合各區塊與分類器。[神經模型](src/cga_pipeline/neural.py)實作 N0 和 N1。各模型的搜尋範圍見[實驗設定](configs/protocol.json)。

## V6 模型代號與對照組

| ID | 方法／用途 | 狀態 |
| --- | --- | --- |
| B0_Word | TF-IDF＋LR | 歷史重現控制 |
| B1_ER | 原E/R融合 | 歷史重現控制 |
| B1R_RegER | 擴大正則化範圍的E/R | 新代理特徵的公平控制 |
| B2_SER | V4語意＋E/R | 預警預算主對照、無合格新候選時的fallback |
| B3_ERInd | V5最高AP融合 | 強AP對照 |
| B4_ERJoint | V5聯合編碼融合 | 可選診斷，不影響選候選所需完整性 |
| C1_Request | E/R＋16維請求／回應詞彙代理 | 待驗證 |
| C2_RoleTime | E/R＋16維管理／過去事件詞彙代理 | 待驗證 |
| C3_DialogueAll | E/R＋全部32維代理 | 待驗證 |
| N0_JointFrozen | 同一MiniLM聯合編碼、只訓練head | 新微調的匹配控制；完整GPU實驗尚未跑 |
| N1_JointFT | 同一MiniLM聯合編碼、encoder＋head任務微調 | 待驗證；完整GPU實驗尚未跑 |

C組用可見文字規則匹配，**不是已驗證的「真的完成請求／真的管理者／真的修復」判斷**。用C1/C2/C3與B1R分別比較；不得只挑最高版本。N0/N1共同讀兩則token，保留相同內容、同head與初始seed，差別是encoder是否接收梯度；不是V4 Tiny的重命名。完整矩陣、參數與採用規則以`configs/protocol.json`為唯一機器可執行標準，文字規範見`docs/EXPERIMENT_PROTOCOL.md`。

## 開始使用

1. clone 完整 repo，或解壓先前交接 ZIP；Notebook 與 `src/configs/data/cache/references` 保持同一結構。單獨下載 ipynb 不包含資料／特徵快取。
2. 開啟`CGA_2018_Experiment_V6.ipynb`。Colab未找到專案時會要求上傳本交接ZIP，僅解壓這個專案目錄。也可在本機Jupyter從專案目錄開啟。
3. 預設只安裝／檢查共用套件、驗證資料、顯示歷史結果、跑工程檢查；新訓練、凍結、封存測試資料實體化、最終測試全為False。
4. 先確認Notebook的控制開關與RUN_ID，再選擇執行CPU LR區塊或GPU神經區塊。若只有部分模型／fold，輸出會標不完整，不能選最終候選。

本機命令：

```bash
python -m pip install -r requirements-core.txt
python scripts/assemble_cache.py
PYTHONPATH=src python -m cga_pipeline.cli verify
python -m unittest discover -s tests -v
PYTHONPATH=src python -m cga_pipeline.cli lr --run team_baselines --models B0_Word B1_ER B1R_RegER B2_SER B3_ERInd
PYTHONPATH=src python -m cga_pipeline.cli lr --run team_proxies --models C1_Request C2_RoleTime C3_DialogueAll
```

GPU神經環境請先依硬體安裝PyTorch，再裝`requirements-neural.txt`。針對已知GTX1080Ti環境提供torch2.7.1/cu118參考安裝區塊；本次工程驗證使用torch2.8.0 CPU，**未驗證實際GPU效能或完整新微調分數**。同一正式neural run必須統一Torch／Transformers／GPU型號／精度，程式會記錄並拒絕混用。FP32、micro batch8、累積2次，effective batch16；OOM不可偷偷改batch／epoch。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-neural.txt
PYTHONPATH=src python -m cga_pipeline.cli neural --run team_neural --enable-training
PYTHONPATH=src python -m cga_pipeline.cli merge --run development_v6 --sources team_baselines team_proxies team_neural
PYTHONPATH=src python -m cga_pipeline.cli summary --run development_v6
```

不同同學使用不同run_id，分配互不重疊的完整model IDs；不要同時寫同一輸出目錄。每model/fold使用atomic JSON checkpoint續跑；CSV是由checkpoint重建的衍生檔，不手工修改。merge檢查科學指紋、套件環境及重疊衝突。任何影響結果的程式／協議／資料／模型來源改動都需新版本及新run_id；不得把不同設定拼成完整五折。

## 統一評估

- 單段預警主指標：五外折AP的等權平均；2018 方法比較另以同協議的 paired Accuracy 為主，見新比較文件。預警次指標ROC-AUC、R20/P20、accuracy與macro-F1（固定.5）、Brier。
- 每外折按分數降序、conversation_id升序打破同分，取ceil(0.2×n)。202或204段都取41段，合計205段。百分位是排名，不是攻擊機率。
- 超參數與neural epoch只在三內折選；不得用外折早停、挑最佳seed或事後調閾值。三個seed[42,43,44]都報，主neural結果是三seed機率平均。
- 候選需完整註冊campaign。相對B2，ΔAP≥.02、R20與合計TP不下降才合格；合格者取AP最高，否則保留B2。這是實用決策門檻，不是統計顯著性檢定。
- 固定OOF group bootstrap 2000次；未涵蓋重新訓練／家族搜尋不確定性。開發集已反覆使用，不能因這份規範而宣稱是全新確認研究。
- 原2018論文採不同LOPO／accuracy設定，本包AP不能直接和原文accuracy相減；沒有完整原文特徵復現時，不能將proxy寫成原方法。

原始2018來源URL／SHA256在`data/DATA_SOURCE.json`，供測試保管員在核可流程後準備原始來源；不要用後來擴增到4188段的版本替換。

## 最後254段：目前不開啟

流程是「完整development比較 → 規則選候選 → 只用development重新選參並fit → 儲存具體模型及證據 → 簽核精確freeze hash → 一次測試」。Notebook相關區塊已寫好但全為False。本包不提供實際測試文字或標籤。

`freeze_run`會拒絕缺少註冊模型、五折、三個neural seeds的campaign。凍結面板固定為B0/B1/B2/B3＋預先選定champion（去重）；若選中neural，也加入N0匹配控制。整個面板一次評估，不能在看到結果後追加、改參數、換候選或重新挑seed。

測試保管員複核後，從`configs/final_release.example.json`建立RELEASED檔，填姓名、時間與freeze.json SHA256，並輸入明確確認字串。沒有釋出、hash不符、模型／程式改動或已消耗過的測試，皆拒絕執行。這是防誤觸流程，不是阻止惡意修改程式的安全邊界。

實際執行前即寫入一次性CONSUMED紀錄；失敗也不自動刪紀錄重跑，需保管員查明是否已接觸標籤／結果。純報表技術錯誤只能對相同已存預測重建報表，不能重訓或改模型。測試AP是254段的單一集合AP，不與五折開發AP平均；同樣前20%取51段，使用同一評估函式及群組配對區間。

## 交接前的工程驗證

本環境禁止Jupyter TCP／IPC kernel連線，因此以IPython順序執行每個程式cell並保存執行版與紀錄；不宣稱已在Colab或真正Jupyter kernel完整執行。Notebook採純Python區塊，無依賴shell magic。

`outputs/verification/`記錄單元／合成資料最終測試流程、dev8特徵重算一致性、實際MiniLM前向／反向smoke、歷史控制重現與Notebook執行檢查。這些不是實際254段測試或完整N0/N1效果。`outputs/verification_controls/`即使有完整控制預測，也不是已完成V6整個campaign，不能拿它直接freeze。

交接包排除模型大權重、joblib快取、sealed holdout與raw資料；CPU LR重跑用固定快取即可。正式神經訓練會下載固定revision的MiniLM；未來授權的最終面板另需舊抽取器權重，來源、位元組數與SHA256均在`model_sources/`。下載、推論不會把CGA文字送往外部推論API。

文章撰寫、結果schema與分工規則見`docs/`。不要把待驗證假說、AI個案解讀、工程smoke或單折分數寫成已驗證的整體改善。

## Git repo 整理後檢查

評估補正後共 20 項測試，18 項通過、2 項可選神經測試因未安裝 Torch／Transformers 而跳過；Notebook 的 18 個程式區塊以 IPython 順序執行，無錯誤。既有歷史工程證據保留原始環境與日期，不當作本次重跑的神經實驗。新診斷與 paired refit 僅使用 development；保留集部分意外接觸但未算分，限制見資料存取紀錄。

本次評估補正的實測與尚未完成事項見 [EVALUATION_FIX_RESULTS.md](docs/EVALUATION_FIX_RESULTS.md)。
