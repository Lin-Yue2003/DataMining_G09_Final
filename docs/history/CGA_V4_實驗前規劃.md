# CGA V4：三個缺口的機制與預先固定比較

本計畫在任何 V4 外層預測產生前寫定。V3 開發結果已被檢視，因此 V4 仍屬探索性研究，沒有因預先寫本文件而變成全新確認實驗。最後 254 段測試繼續封存。

## 1. 語意 S 與 E/R 的互補

Word+E4-selected+R 是既有最佳對照。補做固定 S 權重 1 的 Word+S+E4-selected+R，檢驗語意是否補足情緒／關係特徵。另做聯合權重搜尋 S∈{0,.25,1,4}，E/R∈{.05,.2,1}，C∈{.1,1,10}；允許 S=0，避免強迫使用可能無用的語意。前者是固定權重比較，後者是效能搜尋，不能混為同一消融。

預期：長文中 S 可能提供選取句子漏掉的內容，亦可能引入主題捷徑；整體 AP 不一定上升。舊 Word+S 最佳結果只是診斷依據，不能因此宣稱融合有效。

## 2. 情緒種類與文字覆蓋的 2×2 比較

在相同 Word+E+R 架構，分開測 E4-selected、E28-selected、E4-all、E28-all。selected 完整重用 V3 每則最多三子句且 128-token 截斷的原始分數；all 使用全部子句，每子句以 126 個內容 BPE token 分塊，補 BOS/EOS，保留全部內容 token。長子句先將各塊 sigmoid 分數按內容 token 數加權平均，再沿用逐子句 mean/max、逐輪串接。E4 分組規則沿用 V3；E28 包含原生 neutral 等所有標籤。

E28 相對 E4：112 vs 16 維，恢復被合併或刪除的情緒差異，也可能稀釋原本有用的訊號。all 相對 selected：修復子句挑選及子句尾端截斷這兩種「內容覆蓋」損失，並非只改一項 token 長度。聚合可能淡化罕見的關鍵句，完整覆蓋不代表一定改善。R 維持原本抽取及截斷，Word 原本就讀完整兩則文字。

追加一個固定組合 Word+S+E28-all+R，使用上述聯合權重搜尋；再以相同組合的 S-full 比較 S 截斷損失。S-full 對每輪全部 MiniLM token 以 254-token 內容塊編碼，各塊採原本 mean-pool/L2，依內容 token 數加權平均後 L2；不增加向量維度。這只恢復覆蓋，並未給 encoder 跨塊注意力。

## 3. 任務標籤微調

本工作區只有 CPU。資源基準：Google BERT-Tiny（2 層、128 hidden、4.37M 無 pooler 參數），torch 2.8.0 CPU，2 threads，8×256 tokens 模擬訓練約 0.134 秒/批。選用此模型作可完成的受控實驗；結果不代表大型 DeBERTa/BERT 或全部微調方法的能力。

每輪全部 WordPiece token 以 126-token 內容塊編碼，保留全部 token；以內容 token 加權 mean pooling 得到 h1/h2，分別 L2 正規化，組成 [h1,h2,abs(h2-h1),h1*h2] 共 512 維。所有輸入僅前兩則文字，不含 ID、未來文字或標籤。兩輪各自編碼，沒有跨輪 token 注意力。

對照：①凍結同一 BERT 的特徵 + StandardScaler/LR（C=.1,1,10，三內層選）；②凍結 encoder + 神經 head；③同 encoder + 同 head，encoder 可訓練。②③的 head 都是 dropout(.1)+linear；encoder 的 dropout 在兩者均關閉（eval mode 仍可反向傳播），以維持凍結快取和可訓練路徑的前向一致性。AdamW：encoder lr=1e-4、head lr=1e-3、weight_decay=.01、clip_grad_norm=1；批次 8 段對話、最大 4 epochs、不用學習率搜尋。固定 seeds 42、43；按每 seed／outer fold 的三個 inner validation 平均 AP 選 epoch 1–4（平手選較早），重新初始化後用完整 outer train 訓練所選 epochs，最後才產生 outer validation 分數。不用 outer validation 早停或挑 seed。②③另各輸出預先指定的兩 seed 平均機率，並列單 seed，不能只報最佳 seed。

預期：監督訓練可能學到 CGA 任務特定詞彙／互動訊號；也可能因約八百筆 outer-train、模型容量與訓練預算有限而不穩。凍結對照較差而微調較好，才支持「此模型的任務適配有效」；要超過既有 E/R 才是現有系統的實際改善。這輪不把任務微調輸出直接餵給相同 validation 的 LR，避免監督特徵堆疊洩漏。

## 統一評估與判讀

- 唯一資料：1,016 development，沿用 V3 五外層及其三內層 grouped CV。page/pair/duplicate-prefix 群組不跨折；詞彙、標準化與分類器皆只 fit 當折訓練資料。
- 主指標：五折 AP 的等權平均；次指標 ROC-AUC、Recall@20%、Precision@20%、accuracy(.5)、macro-F1、Brier。AP 是排序指標，調閾值不會改變 AP。
- 重現 Word+E4-selected+R，逐筆 OOF 必須和 V3 相同至 1e-8。不重跑／更換舊資料切分。
- 附長文 >150 words、51–150、≤50 切片，各切片內沿用五折 AP；切片不可直接跨族群比較難度。
- 以固定 OOF 的 group bootstrap 2,000 次估計配對差值區間。這只反映樣本重抽，未涵蓋重新訓練、模型家族搜尋與所有調參不確定性。
- 實用候選門檻：相對舊最佳 ΔAP≥.02 且 R20 不下降；若僅小幅改善或區間跨零，記為待確認，不宣稱顯著提升。所有成功與失敗都保留。不同模組效果不假設可相加。
- 完整執行後才報結果。最後測試本輪不開封。
