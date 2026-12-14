from pathlib import Path
import nbformat as n
ROOT=Path(__file__).resolve().parents[1]

def main():
    cells=[]
    def md(s):cells.append(n.v4.new_markdown_cell(s))
    def code(s):cells.append(n.v4.new_code_cell(s))
    md('''# CGA 2018｜V6 統一實驗與交接 Notebook

先讀同包 README 與 docs/EXPERIMENT_PROTOCOL.md。本Notebook只呼叫共用package，不另外實作一套評估。

**預設 Run all 不訓練新模型、不凍結、不實體化或讀取真實最後254段測試。** 核心套件檢查／安裝、資料完整性與工程檢查可以執行。請 clone 完整 repo，或搭配完整交接 ZIP；Colab 找不到專案時可上傳先前交接 ZIP。

V1–V5是已完成的探索；V6的C組與N組是待驗證假說，不能把smoke test當成整體模型提升。''')
    code('''# 0. 找到完整專案；Colab可上傳交接ZIP。本機請先解壓。
from pathlib import Path, PurePosixPath
import sys, json, zipfile, hashlib, importlib.metadata, subprocess
candidates = [Path.cwd(), Path.cwd()/"cga_handoff_v6", Path.cwd()/"DataMining_G09_Final", Path.cwd()/"cga2018-early-warning", Path("/content/cga_handoff_v6"), Path("/content/cga2018-early-warning"), Path("/content/DataMining_G09_Final")]
ROOT = next((p.resolve() for p in candidates if (p/"configs/protocol.json").is_file()), None)
if ROOT is None:
    try:
        from google.colab import files
    except ImportError:
        raise FileNotFoundError("請 clone 完整 repo 或解壓完整交接 ZIP，從含 configs/protocol.json 的專案根目錄開啟 Notebook。")
    print("請上傳 CGA_2018_Handoff_V6.zip；不要上傳原始全量語料或sealed holdout。")
    uploaded = files.upload()
    zip_names = [name for name in uploaded if name.endswith(".zip")]
    if len(zip_names) != 1: raise ValueError("一次只選完整交接ZIP。")
    with zipfile.ZipFile(zip_names[0]) as archive:
        for name in archive.namelist():
            parts = PurePosixPath(name).parts
            if not parts or parts[0] != "cga_handoff_v6" or ".." in parts or name.startswith("/"):
                raise ValueError("ZIP目錄不符合此交接包，停止解壓。")
        archive.extractall(Path.cwd())
    ROOT = (Path.cwd()/"cga_handoff_v6").resolve()
import runpy
if (ROOT/"scripts/assemble_cache.py").is_file():
    runpy.run_path(str(ROOT/"scripts/assemble_cache.py"))["ensure_bank"](ROOT)
sys.path.insert(0, str(ROOT/"src"))
print("專案位置:", ROOT)
''')
    code('''# 1. 執行控制：科學參數在configs/protocol.json，不在此任意修改。
INSTALL_CORE = True      # 只在缺少/版本不符時安裝固定核心套件
INSTALL_NEURAL = False   # GPU訓練依賴；需時才開啟
DOWNLOAD_BACKBONES = False
RUN_CHECKS = True
RUN_LR = False
RUN_NEURAL = False
FREEZE_FOR_FINAL = False
MATERIALIZE_HOLDOUT = False
ENABLE_FINAL_TEST = False
RUN_ID = "development_v6_1"
LR_MODEL_IDS = ["B0_Word", "B1_ER", "B1R_RegER", "B2_SER", "B3_ERInd",
                "C1_Request", "C2_RoleTime", "C3_DialogueAll"]
NEURAL_MODEL_IDS = ["N0_JointFrozen", "N1_JointFT"]
print("新訓練:", RUN_LR, RUN_NEURAL, "最終測試:", ENABLE_FINAL_TEST)
''')
    code('''# 2. 核心依賴。首次Colab如需重啟kernel，重啟後Run all，開關仍會回到安全預設。
required = [line.strip() for line in (ROOT/"requirements-core.txt").read_text().splitlines() if line.strip()]
missing = []
for requirement in required:
    name, version = requirement.split("==")
    try: actual = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: actual = None
    if actual != version: missing.append(requirement)
if missing:
    if not INSTALL_CORE: raise RuntimeError("核心版本不符。開啟INSTALL_CORE，必要時重啟runtime。" + str(missing))
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT/"requirements-core.txt")], check=True)
else: print("核心套件版本符合。")
''')
    code('''# 3. 只驗證科學核心與凍結資料；不讀測試文字/標籤。
manifest_path = ROOT/"SHA256SUMS.json"
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
    protected = [name for name in manifest if name.startswith(("src/", "data/", "model_sources/"))
                 or name in ["configs/protocol.json", "cache/development_bank.npz"]]
    for name in protected:
        actual = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if actual != manifest[name]: raise ValueError("交接檔案已改動，請記新版本: " + name)
    print("核心檔案完整性通過:", len(protected))
from cga_pipeline.common import protocol, fingerprint
from cga_pipeline.data import development
P = protocol(ROOT)
development_data, outer_folds = development(ROOT)
print(P["protocol_id"], "development:", len(development_data), "outer folds:", len(outer_folds))
print("科學指紋:", fingerprint(ROOT))
print("最後254段狀態: LOCKED；包內只有其split metadata，沒有文字/標籤。")
''')
    md('''## 已完成結果與新假說

下面是歷史OOF表，不是本Notebook剛訓練的V6結果。V5最高AP約0.6490，但同一檢查預算只找到139段，V4找到141段；不能只按最高AP說全面更好。

C1/C2/C3檢查詞彙代理是否提供增量訊號；N0/N1用同一MiniLM聯合輸入檢查任務適配。N1並非V4 Tiny。所有模型ID、搜尋、seed、epoch、採用門檻已先固定。''')
    code('''import pandas as pd
from IPython.display import display
historical = pd.read_csv(ROOT/"references/all_model_summary.csv")
display(historical[["model", "AP_mean", "recall_at_20pct_mean", "TP"]])
display(pd.DataFrame([{"model":name, "family":spec["family"], "status":spec["status"],
                       "required_before_freeze":name in P["campaign"]["required_models"]}
                      for name,spec in P["models"].items()]))
''')
    code('''# 4. 可檢視的新proxy：這些值代表字詞匹配，不是人工行為真值。
from cga_pipeline.features import DialogueProxy, REQUEST_NAMES, ROLE_NAMES
example = pd.DataFrame({"text1":["Could you describe the proposed edit?"],
                        "text2":["I can provide the reasoning in two steps."]})
display(pd.DataFrame(DialogueProxy("all").transform(example), columns=REQUEST_NAMES+ROLE_NAMES))
''')
    code('''# 5. 工程測試。final流程測試使用4筆synthetic fixture，絕不讀真實254段。
if RUN_CHECKS:
    check = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT/"tests"), "-v"],
                           cwd=ROOT, text=True, capture_output=True)
    print(check.stdout + check.stderr)
    if check.returncode: raise RuntimeError("工程檢查未通過，勿開始正式實驗。")
else: print("SKIPPED: checks")
''')
    md('''## Development訓練（預設不執行）

CPU LR使用包內固定無標籤特徵快取，不必下載大模型。每位同學選不同RUN_ID與互不重疊的model IDs，再用README的merge命令合併。不要重切資料、手改CSV或只報最佳fold。

訓練會檢查版本指紋及環境；完成的model/fold有atomic checkpoint，可續跑。科學設定變更必須新protocol及新RUN_ID。''')
    code('''# 6. CPU nested CV；會執行完整五折，只在三內折選參。
from cga_pipeline.cv import run_lr, summarize
if RUN_LR:
    run_lr(ROOT, RUN_ID, LR_MODEL_IDS)
else: print("SKIPPED: CPU新訓練。需要時才將RUN_LR設True。")
''')
    md('''### GPU MiniLM：先設定環境，再明確開啟訓練

固定FP32、micro batch8/effective16、seeds42/43/44、inner-only選1–6epochs。encoder dropout在N0/N1均關閉，head dropout.1。不得外折早停、挑seed或因OOM靜默改batch。

以下cu118/torch2.7.1安裝是針對既有1080Ti環境提供的參考路徑；完整GPUcampaign未在本交接驗證中執行。若要改環境，整個正式neural run保持一致並記錄，不混用不同GPU/版本的seed。''')
    code('''# 7. 可選GPU依賴安裝；不會自動開啟RUN_NEURAL。
if INSTALL_NEURAL:
    subprocess.run([sys.executable, "-m", "pip", "install", "torch==2.7.1", "--index-url",
                    "https://download.pytorch.org/whl/cu118"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT/"requirements-neural.txt")], check=True)
    print("若此kernel先前import過其他Torch版本，請重啟runtime後確認版本。")
else: print("SKIPPED: GPU依賴安裝")
''')
    code('''# 8. 完整N0/N1三seed nested CV。沒有CUDA則拒絕，避免靜默改科學預算。
if RUN_NEURAL:
    from cga_pipeline.neural import run_neural
    run_neural(ROOT, RUN_ID, enabled=True, model_ids=NEURAL_MODEL_IDS)
else: print("SKIPPED: 神經訓練；完整新微調結果仍待跑。")
''')
    code('''# 9. 可以先下載/校驗公開backbone，避免最後測試時才遇到網路問題。完全不碰test資料。
if DOWNLOAD_BACKBONES:
    from cga_pipeline.download import download_model
    for name in ["minilm", "emotion", "nli_fp32", "neural_minilm"]: download_model(name, ROOT)
else: print("SKIPPED: backbone下載")
''')
    code('''# 10. 只顯示這個RUN_ID實際產生的OOF，不把歷史表或smoke冒充完整新結果。
if (ROOT/"outputs"/RUN_ID/"run.json").exists():
    summary = summarize(ROOT, RUN_ID)
    display(summary)
    print("complete_1016=False或completed_folds<5只可列partial。")
else: print("尚未執行正式V6 campaign；上面的表是歷史結果。")
''')
    md('''## 候選選擇與最終development refit（預設不執行）

必要campaign及三seed都完整才可選候選。相對B2需ΔAP≥.02、R20與合計TP不降；無合格者回到B2。不是看到哪個test分數高再挑。

freeze會只用全部development重新三內層選參/epoch與fit，保存具體模型、OOF選擇證據與hash。審閱這份具體freeze後，保管員才可建立RELEASED檔。''')
    code('''# 11. 凍結前先確認RUN_ID已是合併後的完整campaign。
from cga_pipeline.final_test import freeze_run
FROZEN_DIR = ROOT/"outputs/final_frozen"
if FREEZE_FOR_FINAL:
    freeze_info = freeze_run(ROOT, RUN_ID, FROZEN_DIR, enabled=True)
    display(freeze_info)
else: print(freeze_run(ROOT, RUN_ID, FROZEN_DIR, enabled=False))
''')
    md('''## 🔒 最後254段：保留區塊，現在不要用

本包沒有測試文字或標籤，也沒有真實RELEASED檔。以下路徑是保管員未來使用的占位路徑；`False`時函式在開檔前直接返回。

固定面板B0/B1/B2/B3＋champion，必要時加N0。保管員複核freeze SHA256、填姓名/時間並明確確認；不允許改code或在test後追加模型。開測前建立一次性CONSUMED檔，技術失敗也不自動重試。

final AP對254段整體算一次；前20%取51段。不得對test再做五折訓練、挑threshold、挑seed，或將test和development平均成一個分數。''')
    code('''# 12. 最終流程參數：先維持占位值及全部False。
RELEASE_FILE = ROOT/"configs/final_release.json"  # 本包只有LOCKED example，沒有此檔
SEALED_HOLDOUT = ROOT/"private/locked_holdout.jsonl"  # 不在本包
ORIGINAL_RAW = ROOT/"private/raw/paired_conversations.json"  # 不在本包
FINAL_CONFIRMATION = ""  # 審閱具體freeze後，保管員才填規範中的完整字串
''')
    code('''# 13. 可選：保管員從固定原始來源產生sealed test。預設不做，且需同樣的有效release。
from cga_pipeline.custodian import materialize
print(materialize(ORIGINAL_RAW, SEALED_HOLDOUT, ROOT, FROZEN_DIR,
                  RELEASE_FILE, FINAL_CONFIRMATION, enabled=MATERIALIZE_HOLDOUT))
''')
    code('''# 14. 正式單次測試。預設False，此cell不會讀SEALED_HOLDOUT。
from cga_pipeline.final_test import evaluate_final
final_result = evaluate_final(ROOT, FROZEN_DIR, RELEASE_FILE, SEALED_HOLDOUT,
                              FINAL_CONFIRMATION, enabled=ENABLE_FINAL_TEST)
display(final_result)
''')
    md('''## 2018 原文比較補正

先看 docs/PAPER2018_COMPARISON.md。原文是配對特徵差＋paired LR＋LOPO Accuracy；單段 .5 Accuracy 與 AP 都不能直接對照。以下先列 published reference 和舊 OOF 配對排序診斷，兩者不是同協議比較。下方另列 464 對共同樣本的 50／52 維方法重建與同條件比較。''')
    code('''from cga_pipeline.paper2018 import audit_existing, run_paired
print("原文 Table3；不是本次重現結果：")
display(pd.read_csv(ROOT/"references/paper2018_table3.csv"))
print("508 development pairs；舊獨立分類器的配對排序診斷，未重訓，不是LOPO：")
display(audit_existing(ROOT))
''')
    md('''### 共同樣本重現｜464 對、425 頁

使用原開發集的標籤與配對，只保留四則開頭留言 ID 與正規化文字皆吻合的配對。P50 結合兩則留言的 38 個禮貌策略和 12 個提示類型距離，P52 再加兩個毒性分數。ER24 使用情緒與互動特徵，ER24_JOINT 額外加入聯合語意向量。主比較用留一頁驗證，五折檢查穩健性。詳見 docs/OVERLAP.md。重跑會覆寫本機同名結果。''')
    code('''RUN_PAPER2018_GROUPED5 = False
RUN_PAPER2018_LOPO = False
sys.path.insert(0, str(ROOT/"scripts"))
from compare_overlap import run, summarize
for mode, enabled in [("lopo", RUN_PAPER2018_LOPO), ("grouped5", RUN_PAPER2018_GROUPED5)]:
    names = ["P52","P50","ER24","ER24_JOINT"]
    if mode == "grouped5":
        names += ["Polite38","Prompt12","Toxic2"]
    if enabled:
        run(mode,names)
        summarize(mode,names)
    folder = ROOT/"outputs/overlap_v1"/mode
    print(mode, "共同開發樣本，非原文全量。差值為候選模型減參考模型，單位為比例。")
    display(pd.read_csv(folder/"summary.csv").rename(columns={"sum":"correct","size":"pairs","mean":"accuracy"}))
    display(pd.read_csv(folder/"comparison.csv"))
print("保留集部分意外接觸但未算分，見 docs/DATA_ACCESS_LOG.md。")
''')
    md('''## V7｜融合實驗與作業表格

同一批 464 對，機率平均 Mean、等組權重 C、全部欄位 A、訓練折相關性前 76 欄 B。詳見 docs/V7.md。僅重跑開發集，會覆寫 outputs/v7。''')
    code('''RUN_V7 = False
if RUN_V7:
    import v7, v7_analysis
    for protocol_name in ["grouped5","lopo"]:
        v7.run(protocol_name)
    v7_analysis.analyze()
for protocol_name in ["grouped5","lopo"]:
    directory = ROOT/"outputs/v7"/protocol_name
    print(protocol_name, "開發集配對正確率 ↑，Brier ↓，65% 為探索性門檻")
    display(pd.read_csv(directory/"summary.csv").round(4))
    display(pd.read_csv(directory/"ci.csv").round(4))
    display(pd.read_csv(directory/"slices.csv").round(4))
    display(pd.read_csv(directory/"errors.csv").round(4))
display(pd.read_csv(ROOT/"outputs/v7/effects.csv").tail(4).round(5))
''')
    md('''## 交付與寫文章

交付protocol版本、run.json、環境、model/fold checkpoints、完整OOF、summary、配對區間與失敗版本。README、EXPERIMENT_PROTOCOL、RESULTS_AND_WRITING列出所有標準。

- 歷史AP與原2018 LOPO accuracy不能直接相減；proxy不是完整原文復現。
- Balanced corpus上的P20不能直接當自然平台precision。
- AI個案解讀不是人類gold，也不代表已估計不可預測上限。
- 新C/N結果在完整訓練前只寫待驗證；不把工程驗證當效果。
- 最後test出來後只報預先選定champion及固定panel，不再以測試表選冠軍。''')
    nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'},'colab':{'name':'CGA_2018_Experiment_V6.ipynb'}})
    path=ROOT/'CGA_2018_Experiment_V6.ipynb';n.write(nb,path);n.validate(nb);print(path,len(cells),'cells')

if __name__=='__main__':main()
