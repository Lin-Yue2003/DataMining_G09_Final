# CGA 2018：基線、廣泛改進方向與第二輪實驗

日期：2026-12-12（臺灣時間）。全部計算在ChatGPT工作區CPU完成；沒有操作Google Colab，也沒有微調CGA用的Transformer encoder。

## 先看結論

平均AP最高的是 Word+MiniLM-Weighted-LR：0.6262，較Word-LR增加+0.0308；固定OOF的配對分組bootstrap區間為[+0.0046, +0.0530]。額外切分的ΔAP為seed 44：+0.0133、seed 45：-0.0041，顯示增益仍不穩定。前20%檢查recall為25.8%，與Text-LR的25.8%幾乎相同。目前是值得保留的候選，尚不能宣稱穩定或最終泛化改善。

這輪完成34個設定（3個原baseline重跑、31個新增設定）、170次外層模型訓練；每個有超參數的設定使用三內層分組CV。另對7個代表設定用outer seed 44、45執行70次外層訓練，檢查切分敏感度。每一次外層fit還包含相應的內層搜尋，這些數量不是總底層fit次數。

![代表模型比較](../outputs/figures/CGA_V2_comparison.png)

## 任務與比較規則

- 僅讀最早兩則非標題留言，預測第三則以後是否出現人工標註的人身攻擊。前兩則原本均無人工標註攻擊。
- 原始2018配對版，共1,270段。開發資料1,016段；最後254段保持未評估。本次交付的可重跑資料只含開發對話，沒有最後test文字與標籤。
- 沿用V1凍結的五個outer folds，page、pair與完全重複prefix的連通分組不跨fold。詞彙、NB比率、scaler、selector與分類器都在訓練內fit。
- 主指標是五個outer folds各自AP的平均；AP不是accuracy，也不把跨fold合併的AP當主結果。輔助報ROC-AUC、top20% recall與precision。
- MiniLM、SST-2與NLI模型全部凍結，只對開發期可見文字推論。快取不包含用CGA全體標籤學習的表示；每個監督分類器仍在CV內訓練。
- SVM與PairRank使用margin，CSV的`probability`留空，沒有把margin冒充機率；不為這些margin計算Brier。
- 為控制區塊尺度，融合模型在內層選3個C與3組固定權重，共9組候選；單一路徑通常3組。融合模型的搜尋成本較高，報告不把較大搜尋空間當作特徵因果效益。

## 原本13個baseline／對照是什麼

| V1設定 | 內容 | AP |
| --- | --- | --- |
| Word-LR | word unigram／bigram TF-IDF＋LR | 0.5954 |
| Text-LR | word＋char TF-IDF＋LR | 0.5936 |
| C-minus-interaction | 移除兩輪互動群組 | 0.5845 |
| Word-turn2-LR | 只看第二則文字 | 0.5829 |
| B-Top8-LR | 在各訓練 fold 內從26維挑Top8 | 0.5826 |
| C-Structured-LR | 26維表面、詞典語用代理與兩輪互動 | 0.5800 |
| Text+Structured-LR | 文字表示加26維結構特徵 | 0.5767 |
| Word-turn1-LR | 只看第一則文字 | 0.5726 |
| Char-LR | char 3–5gram TF-IDF＋LR | 0.5651 |
| Structured-RF | 26維結構特徵＋隨機森林 | 0.5592 |
| C-minus-pragmatic | 移除逐輪語用代理群組 | 0.5396 |
| A-Surface-LR | 6維：兩輪長度、問號率、驚嘆號率 | 0.5238 |
| Dummy-prior | 只預測訓練先驗，作為無訊號對照 | 0.5000 |

Word-LR是V1主指標最好的預先參照，Text-LR是word＋char的強文字參照。A／B／C與移除群組的設定主要回答特徵是否有用；它們不是13種完全不同的演算法。這些設定也不是原始ACL 2018論文的完整重現，不能直接拿本輪AP與原文accuracy宣稱勝負。

## 廣泛方向：可行性與研究價值

| 方向 | 可行性／成本 | 本輪處理 | 價值與限制 |
| --- | --- | --- | --- |
| 更換分類器 | 高／低成本 | Linear SVM、ComplementNB、NB-log-ratio＋LR／SVM | 先建立可靠強基線；本身研究新意較低 |
| 保留發言角色 | 高／低成本 | 兩輪各自建立TF-IDF、各自嵌入 | 檢驗同樣的詞由發起者或回覆者說是否不同 |
| 非線性交互作用 | 高／低成本 | 26維交叉乘積、梯度提升樹 | 351個線性與交叉項易在小資料上過擬合；不可把純線性差值當新表達能力 |
| 更完整語用代理 | 高／低至中成本 | 78維詞典、否定、直接性、感謝後轉折、跨輪變化 | 透明、易消融；是自訂proxy，沒有宣稱為原論文完整politeness特徵 |
| 一般語意表示 | 高／中成本 | 固定MiniLM，整段／分輪／差與乘積 | 強候選baseline；相似度預訓練未必保留衝突訊號，換編碼器本身也不是新方法 |
| 文字＋語意／語用融合 | 高／中成本 | 內層CV同時選C與區塊權重 | 避免標準化數值特徵壓過單位長度TF-IDF；增益須對照各單一路徑 |
| 同頁面配對學習 | 高／低成本 | Word與MiniLM的PairRank-LR | 僅訓練損失使用pair；預測不使用頁面／pair ID。Word增益幾乎為零 |
| 情緒變化 | 高／中成本 | 固定SST-2 DistilBERT的8維逐輪與變化特徵 | 電影情緒與維基討論有domain shift；負面情緒不等於未來攻擊 |
| 矛盾／蘊含關係 | 高／中成本 | 固定SNLI／MultiNLI模型，雙向12維特徵 | 內容矛盾不等於人際衝突；可作輔助，不應直接解讀為攻擊機制 |
| 更早／動態預警 | 中／中成本 | 本輪沒有實作第三輪以後的動態模型 | 最有機會形成任務貢獻；第k輪已出現攻擊的案例必須退出at-risk集合，再預測k之後 |
| 長留言分塊與截斷處理 | 高／中成本 | 本輪保留256-token截斷，尚未新增分塊模型 | 可先查長文本切片是否較差；不能因為只對某一模型開更多輸入就宣稱表示法更好 |
| BERT／DistilBERT微調 | 中／較高成本 | 本輪未做CGA監督式encoder微調 | 工作區只有CPU；完整nested CV多次微調成本高，小樣本須控early stopping與多seed |
| 領域資料與跨資料集轉移 | 中／較高成本 | 本輪未混入expanded版或其他語料 | 可能比堆特徵有效；須先定義相同任務與重複對話／頁面排除，保持最後test隔離 |
| LLM抽取對話行為 | 中／推論與驗證成本 | 本輪未呼叫付費LLM API | 可抽取嘲諷、針對人／針對論點、修復意圖；提示固定，需人工抽查與版本／成本紀錄 |
| 人工檢查預算與不確定性 | 高／低至中成本 | 本輪固定20%並報precision與recall | 實務效用可成貢獻；改閾值或校準不會自動改善AP，應在訓練內選規則 |

本輪78維PragmaticV2：原26維＋兩輪各17個代理量＋15個非線性變化／乘積＋3個方向性交互。26維全交叉版本另有351個原始與交叉項。MiniLM每段384維，分輪768維，加入絕對差、逐維乘積與cosine後1537維。SST-2衍生8維；NLI雙向與差異共12維。所有定義、詞典與超參數候選均隨程式交付。

## 完整第二輪結果

表中的「±」是5 folds的標準差，不是95%信賴區間。所有數字仍是開發期。

| 設定 | AP ± fold SD | ROC-AUC | Recall@20% | Precision@20% |
| --- | --- | --- | --- | --- |
| Word+MiniLM-Weighted-LR | 0.6262 ± 0.0223 | 0.6144 | 25.8% | 63.9% |
| Text+MiniLM-Weighted-LR | 0.6153 ± 0.0372 | 0.6225 | 25.8% | 63.9% |
| Word-MiniLM-SoftVote | 0.6140 ± 0.0346 | 0.6174 | 25.8% | 63.9% |
| MiniLM+SentimentNLI-Weighted-LR | 0.6063 ± 0.0349 | 0.6083 | 25.8% | 63.9% |
| Text+Structured-Weighted-LR | 0.6027 ± 0.0288 | 0.5925 | 26.0% | 64.4% |
| Text+PragmaticV2-Weighted-LR | 0.6021 ± 0.0258 | 0.6050 | 25.6% | 63.4% |
| Word-TurnAware-LR | 0.6020 ± 0.0311 | 0.5997 | 24.6% | 61.0% |
| MiniLM+PragmaticV2-Weighted-LR | 0.6007 ± 0.0386 | 0.6119 | 25.8% | 63.9% |
| MiniLM-Turns-PairRank-LR | 0.6004 ± 0.0348 | 0.5944 | 25.6% | 63.4% |
| MiniLM-Turns-LR | 0.5980 ± 0.0369 | 0.5997 | 26.0% | 64.4% |
| Word-ComplementNB | 0.5979 ± 0.0240 | 0.5950 | 24.4% | 60.5% |
| Word-LinearSVM | 0.5965 ± 0.0185 | 0.5914 | 25.2% | 62.4% |
| Word-PairRank-LR | 0.5961 ± 0.0172 | 0.5925 | 25.2% | 62.4% |
| Word-LR | 0.5954 ± 0.0177 | 0.5933 | 25.2% | 62.4% |
| Word+Sentiment-Weighted-LR | 0.5945 ± 0.0157 | 0.5915 | 24.6% | 61.0% |
| Word+NLI-Weighted-LR | 0.5943 ± 0.0236 | 0.5930 | 24.6% | 61.0% |
| Text-LR | 0.5936 ± 0.0113 | 0.5907 | 25.8% | 63.9% |
| MiniLM-Turns-RBF-SVM | 0.5934 ± 0.0228 | 0.5975 | 25.2% | 62.4% |
| MiniLM-Relations-LR | 0.5932 ± 0.0299 | 0.6009 | 24.4% | 60.5% |
| Word-NBSVM | 0.5899 ± 0.0258 | 0.5943 | 24.8% | 61.5% |
| PragmaticV2-HistGB | 0.5895 ± 0.0441 | 0.5917 | 23.6% | 58.5% |
| Word+SentimentNLI-Weighted-LR | 0.5892 ± 0.0166 | 0.5933 | 24.4% | 60.5% |
| PragmaticV2+SentimentNLI-LR | 0.5888 ± 0.0378 | 0.5804 | 25.4% | 62.9% |
| PragmaticV2-LR | 0.5871 ± 0.0360 | 0.5734 | 25.0% | 62.0% |
| Text-LinearSVM | 0.5867 ± 0.0139 | 0.5824 | 24.2% | 60.0% |
| MiniLM-Joint-LR | 0.5832 ± 0.0431 | 0.5973 | 24.4% | 60.5% |
| Word-NBRatio-LR | 0.5823 ± 0.0183 | 0.5887 | 25.0% | 62.0% |
| C-Structured-LR | 0.5800 ± 0.0324 | 0.5671 | 25.2% | 62.4% |
| C-HistGB | 0.5591 ± 0.0301 | 0.5534 | 23.0% | 57.1% |
| Task-Sentiment-LR | 0.5363 ± 0.0248 | 0.5388 | 20.5% | 50.7% |
| Task-NLI-LR | 0.5351 ± 0.0253 | 0.5379 | 21.9% | 54.1% |
| Task-SentimentNLI-LR | 0.5345 ± 0.0334 | 0.5491 | 21.3% | 52.7% |
| C-Interactions-LR | 0.5297 ± 0.0141 | 0.5203 | 20.9% | 51.7% |
| MiniLM-RelationOnly-LR | 0.5294 ± 0.0233 | 0.5231 | 20.7% | 51.2% |

### 相對最強V1 baseline的差值

| model | ΔAP | 探索性95%區間 | folds_won |
| --- | --- | --- | --- |
| Word+MiniLM-Weighted-LR | +0.0308 | [+0.0046, +0.0530] | 4 |
| Text+MiniLM-Weighted-LR | +0.0199 | [-0.0123, +0.0526] | 3 |
| Word-MiniLM-SoftVote | +0.0186 | [-0.0152, +0.0496] | 4 |
| MiniLM+SentimentNLI-Weighted-LR | +0.0109 | [-0.0306, +0.0503] | 3 |
| Text+Structured-Weighted-LR | +0.0073 | [-0.0221, +0.0356] | 3 |
| Text+PragmaticV2-Weighted-LR | +0.0067 | [-0.0262, +0.0394] | 3 |
| Word-TurnAware-LR | +0.0066 | [-0.0203, +0.0309] | 4 |
| MiniLM+PragmaticV2-Weighted-LR | +0.0053 | [-0.0384, +0.0455] | 4 |
| MiniLM-Turns-PairRank-LR | +0.0050 | [-0.0363, +0.0425] | 3 |
| MiniLM-Turns-LR | +0.0027 | [-0.0414, +0.0423] | 3 |

2,000次配對分組bootstrap，對同一批固定OOF預測重抽page／pair／duplicate連通群組。這描述樣本條件變異，不涵蓋重新訓練、分組種子或研究者反覆選方法的不確定性。CSV另附對31個新增候選的保守同時區間；也不把它當最終test的統計推論。

### 避免只挑outer結果最高的方法

另在每個outer fold，只根據內層CV選擇模型家族，再使用那個模型的outer預測。這兩列是既有預測的選擇策略，不是額外訓練模型。

| model | AP ± SD | Recall@20% |
| --- | --- | --- |
| InnerSelect-AllV2 | 0.6143 ± 0.0289 | 25.6% |
| InnerSelect-Semantic | 0.5938 ± 0.0244 | 25.2% |

所有V2方向是在看過V1開發結果後提出，因此即使內層有選模型，整個研究流程仍是探索性；254段保留test才是未來方法凍結後的最後評估。

## 換分組folds是否仍成立

原始outer seed為43，下表使用44與45；最後holdout不變。每組seed內的方法使用完全相同folds與評估規則。這些是同一開發資料的切分敏感度，不能當成兩份獨立資料集，也不把10 folds當成獨立樣本做顯著性檢定。

| model | outer_seed | AP | delta_AP_vs_word | recall_at_20pct |
| --- | --- | --- | --- | --- |
| MiniLM-Joint-LR | 44 | 0.5550 | -0.0445 | 23.0% |
| MiniLM-Joint-LR | 45 | 0.5362 | -0.0573 | 21.9% |
| PragmaticV2-LR | 44 | 0.5801 | -0.0194 | 24.4% |
| PragmaticV2-LR | 45 | 0.5771 | -0.0164 | 24.2% |
| Text-LR | 44 | 0.5954 | -0.0041 | 25.2% |
| Text-LR | 45 | 0.5917 | -0.0018 | 24.8% |
| Word+MiniLM-Weighted-LR | 44 | 0.6127 | +0.0133 | 26.6% |
| Word+MiniLM-Weighted-LR | 45 | 0.5894 | -0.0041 | 24.8% |
| Word+SentimentNLI-Weighted-LR | 44 | 0.5977 | -0.0018 | 24.2% |
| Word+SentimentNLI-Weighted-LR | 45 | 0.5801 | -0.0134 | 24.0% |
| Word-ComplementNB | 44 | 0.5890 | -0.0104 | 24.8% |
| Word-ComplementNB | 45 | 0.5923 | -0.0012 | 24.4% |
| Word-LR | 44 | 0.5995 | +0.0000 | 26.0% |
| Word-LR | 45 | 0.5935 | +0.0000 | 24.6% |

![切分敏感度](../outputs/figures/CGA_V2_split_sensitivity.png)

## 追加實驗：直接對齊人工檢查預算

這3個設定是在主實驗顯示「AP提高但Recall@20%幾乎未變」之後才提出的探索性追加，沒有混入原34設定的主比較與家族選擇。只改內層選參指標為Recall@20%；Word-LR、Text-LR、融合模型同樣採此目標，保留相同外層folds。這是改變排序訓練／選參目標，不是挪動分類閾值。

| model | AP | Recall@20% | Precision@20% |
| --- | --- | --- | --- |
| Word+MiniLM-Weighted-LR | 0.6262 | 25.8% | 63.9% |
| Word-LR | 0.5954 | 25.2% | 62.4% |
| Text-LR | 0.5936 | 25.8% | 63.9% |
| Word+MiniLM-Budget20-LR | 0.6080 | 25.2% | 62.4% |
| Word-LR-Budget20 | 0.5954 | 25.2% | 62.4% |
| Text-LR-Budget20 | 0.5936 | 25.8% | 63.9% |

| model | reference | ΔRecall百分點 | 探索性95%區間百分點 |
| --- | --- | --- | --- |
| Word-LR-Budget20 | Word-LR | +0.00 | [+0.00, +0.00] |
| Text-LR-Budget20 | Text-LR | +0.00 | [+0.00, +0.00] |
| Word+MiniLM-Budget20-LR | Word+MiniLM-Weighted-LR | -0.59 | [-2.30, +1.37] |
| Word+MiniLM-Budget20-LR | Word-LR-Budget20 | +0.01 | [-2.51, +3.39] |
| Word+MiniLM-Budget20-LR | Text-LR-Budget20 | -0.59 | [-3.00, +2.71] |
| Word+MiniLM-Budget20-LR | Text-LR | -0.59 | [-3.00, +2.71] |

追加後共37個設定、185次原始外層fold訓練；再加兩組seed的70次敏感度訓練，共255次外層fit。每次外層fit仍各自包含內層搜尋。Recall區間同樣只是在固定OOF上配對重抽群組；不能從事後試驗挑最高值再宣稱正式成功。

## 怎麼判斷下一步

1. 把Word-LR與Text-LR保留為主基線；ComplementNB值得保留為低成本分類器對照。不要以「模型更深」作為研究貢獻。
2. 先比較文字、單獨語意、融合三者，再決定是否值得接CGA監督式encoder微調。若融合只小幅上升且區間跨0，就寫成候選訊號，不寫「已顯著改善」。
3. 手工互動與情緒／NLI代理若沒有穩定超越文字基線，先停止擴張詞典；先由錯誤案例確認究竟缺少語境、長文內容還是未來本來不可預測。
4. 若要有較完整的專題敘事，優先考慮「相同人工檢查預算下，何時加入下一輪對話才值得」與「哪些對話仍無法提早辨識」。動態任務須先重定義at-risk集合與未來label，不能讓已發生攻擊的第三輪直接解題。
5. 最終方法、切分、指標與決策規則凍結後，才執行最後254段一次評估。本輪不解鎖。

## 驗證與可重現性

三個重跑控制與V1逐段OOF機率的最大差：Word-LR=0、Text-LR=0、C-Structured-LR=0。這排除了因換工作區或程式重構而讓baseline數字漂移的疑慮。7項protocol／特徵測試通過，涵蓋prefix-only、內外層group隔離、NB訓練統計、embedding組合、SVM margin及配對損失的訓練／預測界線。

`outputs/`保留每fold指標、每段OOF分數、全部內層搜尋、事前候選清單、模型選擇、比較區間、長度切片與開發錯誤案例。`cache/`隨包附固定開發文字的向量／代理快取，可直接重跑分類器。ONNX權重未打包；如需重算特徵，下載程式使用固定revision與SHA-256。快取是外部固定模型的輸出，不是最終test預測。

錯誤案例僅為開發期人工分析材料；不能從一段友善開頭與後續label反推對話者意圖。人工解釋需要回看案例，不能將推測寫成已驗證因果機制。

## 參考來源

- Zhang et al. (2018). [Conversations Gone Awry](https://aclanthology.org/P18-1125/)：開頭預測任務與語用線索。
- Wang & Manning (2012). [Baselines and Bigrams](https://aclanthology.org/P12-2018/)：NB比率與文字分類基線；本輪為自行實作變體，非逐項完整重現。
- Chang & Danescu-Niculescu-Mizil (2019). [Trouble on the Horizon](https://aclanthology.org/D19-1481/)：對話發展中的動態預警，不能宣稱本專題首次提出此任務。
- [all-MiniLM-L6-v2官方模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)：固定384維嵌入。
- [DistilBERT SST-2官方模型卡](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)：外部情緒模型，非CGA預測模型。
- [NLI MiniLM官方模型卡](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768)：SNLI／MultiNLI訓練、contradiction／entailment／neutral分數。
