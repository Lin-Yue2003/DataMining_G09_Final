# 資料集取得、版本與測試封存

## 本專題固定使用哪個版本？

Conversations Gone Awry，**ACL 2018 原始 paired corpus，1,270 段對話**。原始來源：

- [Cornell 原始 paired_conversations.json](https://zissou.infosci.cornell.edu/socialkit/datasets/conversations-gone-awry-corpus/paired_conversations.json)
- [Cornell ConvoKit 資料說明](https://convokit.cornell.edu/documentation/awry.html)
- [原論文與資料入口](https://www.cs.cornell.edu/~cristian/Conversations_gone_awry.html)

ConvoKit 目前一般下載入口提供 **4,188 段、含 2019 擴充**的版本，不能直接替換本 repo 資料，也不能套用它的 split 當成本專題的 split。

固定原始 JSON 的 SHA256：

```text
9318b834453bc9469cf028d299b8fb8bce2b310c7567eca21ec982d25bb58303
```

來源與 checksum 同時保存在 `data/DATA_SOURCE.json`。若下載後 checksum 不符，停止並確認版本；不可只更新 checksum 繼續跑。

## 一般同學：clone 後即可跑 development

repo 已包含：

| 路徑 | 內容 |
| --- | --- |
| `data/examples.jsonl` | 1,016 段 development 的前兩則留言及標籤 |
| `data/cv_folds.csv` | 固定五外折訓練／驗證名單 |
| `data/split_manifest.csv` | 固定分組及分割；test 僅 ID／群組／前綴 hash，不含文字與標籤 |
| `cache/development_bank.npz.part00`／`part01` | 固定 development 的凍結特徵分段；還原為 `development_bank.npz` 供 LR 重跑 |

**不必下載全量原始 JSON，也不必安裝 ConvoKit。** 先執行：

```bash
python scripts/assemble_cache.py
PYTHONPATH=src python -m cga_pipeline.cli verify
```

資料檔已做 SHA256 驗證；不要重新隨機切分、重建標籤或按模型錯誤刪除對話。`data/examples.jsonl` 只供本專題開發實驗，使用與再散布應遵循 Cornell 原始資料條款及來源素材條款；本 repo 不為第三方資料另行授權。

## 測試保管員：如何下載原始資料？

全量 JSON 包含最後 254 段測試的內容。先完成 development 比較、具體模型 freeze 與 release 核可，再由測試保管員下載；一般開發流程不需要這一步。

```bash
# 只有測試保管員在模型凍結、核可後執行；不會自動評估
python scripts/download_dataset.py --download-original --test-custodian
```

預設寫入 `private/raw/paired_conversations.json`，下載完成會檢查 SHA256；失敗不會保留成正式檔案。不列印文字或標籤，不產生模型分數。`private/` 已排除於 Git。

也可手動下載並校驗（同樣只限測試保管員）：

```bash
mkdir -p private/raw
curl --fail --location --output private/raw/paired_conversations.json \
  https://zissou.infosci.cornell.edu/socialkit/datasets/conversations-gone-awry-corpus/paired_conversations.json
python scripts/download_dataset.py --verify-original private/raw/paired_conversations.json
```

下載和校驗**不是測試資料釋出許可**。後續用 Notebook 的預設關閉區塊，或 `cga_pipeline.cli materialize`，在相同 freeze hash／release／確認字串通過後，才建立封存測試檔，再用 `final` 一次評估整個預定面板。完整要求見 [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)。

## 模型權重怎麼取得？

- CPU LR：直接使用 repo 的 development bank，無需下載大權重。
- N0／N1：啟用正式 GPU 訓練時，由程式下載固定 revision 的 MiniLM。
- 授權後的最終面板特徵抽取：依 `model_sources/*.json` 下載指定來源、大小與 SHA256 的權重。
- 可於 Notebook 打開 `DOWNLOAD_BACKBONES` 預先下載。它與 `ENABLE_FINAL_TEST` 是不同開關；下載 backbone 不會讀取 CGA test。

不可私自換模型 revision、使用外部推論 API 處理對話或把權重／raw／sealed holdout commit 到 repo。維持資料與模型版本，才能合併同學的結果。

## 引用

Justine Zhang, Jonathan P. Chang, Cristian Danescu-Niculescu-Mizil, Lucas Dixon, Yiqing Hua, Nithum Thain, and Dario Taraborelli. 2018. *Conversations Gone Awry: Detecting Early Signs of Conversational Failure*. ACL 2018. 本專題的 grouped CV 與主指標不同於原論文，結果不得直接視為原文評估協議的完整復現。

## 固定特徵快取的還原

因上傳介面單次大小限制，原始快取以兩個 binary parts 存放；不是量化或重新抽取。Notebook 第一個程式區塊自動還原；CLI 先跑 `python scripts/assemble_cache.py`。還原檔 SHA256 必須等於 `cache/development_bank.meta.json`，維持逐 byte 相同及相同科學指紋。還原檔不追蹤 Git；兩個 parts 需要一併 clone。


V6.2 另用 Cornell 新版 ZIP 取得開頭留言特徵，下載連結、校驗碼與對齊條件見[共同樣本說明](OVERLAP.md)。
