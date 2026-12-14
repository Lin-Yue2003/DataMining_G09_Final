# CGA 2018｜Early Warning：V6 統一實驗

本包統一資料、Notebook、共用程式、評估與最終測試規範，供同學分工重跑與撰寫文章。**V6新增方法仍是待驗證假說，不能把工程smoke test寫成已獲得模型增益。** 最後254段測試的文字、標籤及原始全量語料均不包含在包內。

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

| 已完成設定 | 五折平均AP | Recall@20% | 檢查205段找到的正例 |
| --- | ---: | ---: | ---: |
| Word-LR | 0.5954 | 0.2519 | 128 |
| Word＋MiniLM | 0.6262 | 0.2579 | 131 |
| Word＋情緒E＋關係R | 0.6383 | 0.2755 | 140 |
| V4：Word＋S＋E/R | 0.6420 | 0.2775 | 141 |
| V5：E/R＋較深的獨立編碼表示 | 0.6490 | 0.2736 | 139 |
| V5：E/R＋較深的聯合編碼表示 | 0.6423 | 0.2716 | 138 |

最高AP不等於有限檢查預算下最好。V5最高AP對V4的增益區間跨零，前20%召回也略低，尚無全面更好的版本。V4的Tiny微調沒有超過既有系統；V5較深encoder「單獨」比較中，聯合編碼AP 0.6084、獨立0.5775，但融合收益未直接疊加。完整歷史表在`references/`，不是V6新實驗。

診斷已發現：舊R選句會漏掉核心問題／建議；一般NLI轉成對話關係提示後有不符合預期的短例；有些hard cases含缺失連結／外部指涉、合理管理通知、間接回應。這些是待驗證機制，不是已證明的錯誤原因。AI輔助複核不是獨立人類gold；保留原標籤、不因模型答錯刪例。資料與案例報告在`docs/`、`diagnostics/`。

## V6固定的改進方向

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

- 主指標：五外折AP的等權平均；次指標ROC-AUC、R20/P20、accuracy與macro-F1（固定.5）、Brier。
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

本次 repo 安裝核心／Notebook 需求後，11 項核心測試通過，2 項可選神經測試因本次未安裝 Torch／Transformers 而跳過；16 個 Notebook 程式區塊以 IPython 順序執行，無錯誤。前述 V6 工程證據仍保留其各自原始環境與日期，不當作本次重新執行神經實驗。新增下載器以合成檔驗證 checksum 接受／拒絕及保管員開關；未下載全量原始語料、未讀取或評估封存測試。
