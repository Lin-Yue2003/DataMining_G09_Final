# CGA-HANDOFF-V6.0 實驗規範

> V6.1 補正：本文件原有 AP／R20／單段 Accuracy 規則屬於獨立預警實驗，不能證明優於 2018。原論文的 paired-classifier 與 LOPO 對照改由 `configs/paper2018_protocol.json` 及 [PAPER2018_COMPARISON.md](PAPER2018_COMPARISON.md) 定義。原 50/52 維特徵尚未重現。保留集資訊狀態另見 [DATA_ACCESS_LOG.md](DATA_ACCESS_LOG.md)。


## 固定任務與資料

只讀原ACL2018 paired corpus的前兩則非section-header留言，依timestamp排序，原檔順序打破同時間。沿用既有clean_text；label是兩則之後任一原註記personal attack。不得用未來文字、後續輪數、未來toxicity、verified、來源page/title、speaker ID、標籤本身作特徵。ID僅用於切分、快取查找、同分排序和稽核。

保留全部既有1016 development，且不依hard-case是否答錯重標或刪除；254最後測試不在本包。資料、外折表及manifest雜湊已固定。page、pair、相同清理後前綴透過原連通群組隔離；五外折、每次三內折都檢查這些群組。不得讓同學重新random split。

## 模型與搜尋

共11個註冊ID，B4可選，其餘10個是凍結候選前的必要campaign。全部LR搜尋採GridSearchCV average_precision，error_score=raise，refit=True；不得在外折選參。完全相同候選分數採ParameterGrid既有順序，neural epoch平手採較早輪。

- Word：text1 + TURNBREAK + text2，word1–2gram，max_features12000，min_df2，sublinear_tf=True；TF-IDF預設lowercase/token規則/L2照sklearn。liblinear LR max_iter3000、seed42。詞彙與scaler僅在當折training fit。
- B1：24維E/R；C=.1/1/10，層權重=.05/.2/1。
- B2：B1＋768維原MiniLM分輪表示；相同C／層權重，S權重0/.25/1/4。
- B1R及C1/C2/C3：C=.001/.01/.1/1/10，層權重=.01/.05/.2。C組在ER上加request16、role/time16或全部32維，訓練內StandardScaler。
- B3/B4：同上述C與層權重，另加入1536維既有獨立／聯合DeBERTa表示，語意權重0/.25/1。保留先前特徵定義，不把未驗證的新抽取結果冒充既有基線。
- C特徵的字典、regex及順序在features.py的REQUEST_NAMES、ROLE_NAMES、RULES；文字匹配是proxy，不代表已解決反諷、共指、意圖或時間推理。任何規則更新都須新protocol版本。

## N0/N1共同設定

MiniLM固定repo/revision及來源SHA256；hidden384、6層。兩輪聯合輸入[CLS]t1[SEP]t2[SEP]，原始WordPiece長度總數最多509，反覆從較長輪尾端刪token；兩版保留完全相同內容。content token逐輪mean、L2，接[h1,h2,absdiff,product]1536維，head dropout.1＋linear。這不同於原MiniLM一般單句256token底座；N0控制共同packing改變。

N0固定encoder、訓練head；N1訓練encoder和head。兩者encoder都維持eval mode以關閉encoder dropout，但N1仍可反向傳播。FP32、不開AMP/TF32；head dropout開啟。固定AdamW：encoder lr2e-5、head lr1e-3、weight_decay.01、clip_norm1；固定LR、無warmup。micro batch8，每2批累積為effective16；最後不足16者按實際樣本數加權一次step。

seeds固定42/43/44。每outer/seed，分別重置模型跑3個inner至6epochs，以三inner mean AP選1–6，重新初始化、完整outer train訓練所選epochs，之後才預測outer validation。不在outer validation早停。encoder有task adaptation的權重／特徵不能跨fold快取；凍結N0表示可在全部development文字上無標籤快取。主預測固定平均三seed sigmoid機率；保留單seed，不挑最好seed。

正式neural run統一Torch/Transformers/tokenizers/Python版本、GPU型號及精度；CPU LR與GPUneural可不同任務環境，但同一類型run不可混用。程式會記錄並拒絕衝突。Deterministic設定不是跨所有硬體／版本的bitwise保證；正式比較需同環境。OOM、降epoch、換模型或改lr都須記新版本，不得靜默降規格。

## 評估與選候選

五折AP等權平均為主；另外報AP std（折間變異，不是信賴區間）、AUC、R20/P20、accuracy、macro-F1、Brier。閾值固定.5，排名按score降序／ID升序。每fold取ceil(20%×n)，共205段；不要round、不要先全體OOF混在一起取20%。POOLED AP可另作診斷但不能取代主表。

內層seed=142+outer_fold；final development refit的三內折seed=6142。LR只搜尋註冊grid；neural只選註冊epochs，不另挑lr/batch/seed。各family選擇已經受既有development結果影響，所以OOF報告仍是探索性。

對B2做同樣本配對group bootstrap2000次，seed6142，仍計五折AP平均。區間條件於固定預測，未納入重新訓練／家族搜尋；不得據此單獨宣稱確認性顯著改善。候選規則：完整campaign後，相對B2 ΔAP≥.02、meanR20不降、合計review TP不降；合格者AP最高，AP差≤1e-6先比R20，再依protocol complexity_order。無合格者保留B2。這個門檻是專題實用決策規則，不是p值。

## 最終測試與授權界線

最後test預設鎖定，Notebook的ENABLE_FINAL_TEST=False；也有FREEZE_FOR_FINAL=False與MATERIALIZE_HOLDOUT=False。不得改protocol內科學設定來「開鎖」，執行開關屬Notebook流程變數，release另檔保存。

完成全部必要development預測與所有seed → 規則選champion → 以全部development重新三內層選參／epoch並fit → 固定面板與模型權重 → 保存完整selection證據和SHA256 → 測試保管員審閱具體freeze → release姓名/時間/hash → 單次執行。

panel=B0/B1/B2/B3加champion去重；若champion是neural加N0。面板不能在看test後增刪。封存資料重建助手只接受原2018來源checksum及固定test IDs，且同樣需有效release；本次不執行。測試檔由保管員另存private目錄，不上傳共享實驗包。

測試開始前exclusive建立CONSUMED檔，重跑拒絕；失敗保留FAILED紀錄，不自動刪除重試。若技術錯誤已暴露結果，不得改模型後再試。只能在保管員確認後，對完全相同已存預測重建報表，不重新擬合／重新選候選。

測試指標對254段整體算一次、R20取51段。final paired CI用同一群組重抽概念，全部rows視為單一fold，不能對test再切五fold訓練／挑參數。test結果與development分開成表；不混合報平均。比較原2018須另對齊原protocol，本輪不宣稱完整復現。

## 修改、分工與文章

唯一權威設定為configs/protocol.json及共用src；Notebook不另寫另一套fit/metric。run fingerprint包含程式、protocol、真實資料檔、來源manifest和固定feature bank。修改即新版本／run_id，不能接續舊checkpoint。輸出CSV不手改，以atomic model/fold JSON重建；同學不同run_id，model IDs不重疊，再用merge檢查指紋／環境。

文章須分清：已完成歷史基線、V6待驗證方法、工程驗證、個案診斷。不能用AI複核當人類gold，不能用極端9例估計錯誤類型盛行率，不能看後續後宣稱早期因果已明確，也不能按模型錯誤刪資料以提升分數。
