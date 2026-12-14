# 安裝與執行環境

所有命令從 repo 根目錄執行。Python 固定使用 **3.12**；同一正式 run 的精確 Python patch、核心套件及 neural 硬體資訊必須一致，程式會記錄並檢查。repo 提供套件規格，不上傳虛擬環境本體。

## CPU：LR 基線、代理特徵與規範檢查

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt -r requirements-dev.txt
python scripts/assemble_cache.py
PYTHONPATH=src python -m cga_pipeline.cli verify
python -m unittest discover -s tests -v
```

純 CPU LR 不需 Torch。未安裝 Torch／Transformers 時，兩項神經工程檢查會顯示 skipped，其他檢查仍須通過。Notebook 需要的 Jupyter kernel 相關套件在 `requirements-dev.txt`；可用 `python -m ipykernel install --user --name cga-v6` 註冊現有 Jupyter 的 kernel。啟動 UI 另安裝 JupyterLab，並記錄安裝版本。

## GPU：N0／N1 的正式三 seed 比較

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt -r requirements-dev.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-neural.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -m unittest discover -s tests -v
PYTHONPATH=src python -m cga_pipeline.cli neural --run team_neural --enable-training
```

Torch 2.7.1／cu118 是針對組內已知 GTX 1080 Ti 環境的參考版本。**此 repo 尚未完成該 GPU 環境的正式訓練驗證**；工程 smoke 使用 Torch 2.8.0 CPU，不能當成 GPU 成功證據。需要 NVIDIA GPU 與相容驅動；不需為下載 wheel 修改系統 CUDA。

正式設定：FP32、micro batch 8、gradient accumulation 2、effective batch 16；seeds 42／43／44。不可因 OOM 默默改 batch／precision／epoch，或混用不同硬體與套件結果。若需要調整，先更新協議、另開 run，並重新建立匹配對照。

## CPU 神經工程檢查（非正式效果實驗）

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-neural.txt
python -m unittest discover -s tests -v
```

這可執行小型合成 Bert 的梯度與累積檢查。正式 N0／N1 訓練會要求 CUDA；不以 CPU smoke 宣稱完整微調完成。

## Colab

1. 先在 Colab Terminal clone repo（使用 GitHub 的正常驗證流程；不要把 token 寫進 Notebook／URL／輸出）。
2. 在 repo 根目錄開啟 Notebook；若以 Colab 網頁載入 Notebook，先讓 `/content/DataMining_G09_Final` 存在。
3. 純 Notebook 的 ZIP 上傳入口仍支援先前交接 ZIP；單獨 ipynb 無法取代完整 repo。
4. 執行 neural 前先選 GPU runtime 並檢查套件與 GPU 型號。所有會訓練／freeze／讀取測試的開關預設關閉。

Colab runtime／預裝套件會變動，本專案未宣稱已在 Colab 跑完完整 GPU campaign。分工結果仍須通過指紋與環境一致性檢查，才可合併。

## 分工與重現

- 不同同學分配不同 model IDs、使用不同 run IDs；完整五折才算一個可報告結果。
- 安裝後保留 `python --version`、`python -m pip freeze` 與 GPU 資訊，放到該 run 的本機輸出中。
- `outputs/verification*` 是封存的工程證據；新的訓練輸出預設不追蹤 Git，需審查後才加入。
- 主評估、模型矩陣、選參與最終測試門檻以 `configs/protocol.json` 和 [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) 為準。
