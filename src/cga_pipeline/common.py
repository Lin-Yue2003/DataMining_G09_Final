import hashlib,json,os,platform,tempfile
from pathlib import Path
import importlib.metadata

ROOT=Path(__file__).resolve().parents[2]

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def json_hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text())
def write_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=p.parent,delete=False) as f:
        json.dump(value,f,ensure_ascii=False,indent=2,default=str);tmp=f.name
    os.replace(tmp,p)
def protocol(root=ROOT):return read_json(Path(root)/'configs/protocol.json')
def fingerprint(root=ROOT):
    root=Path(root);p=protocol(root)
    code={str(f.relative_to(root)):digest(f) for f in sorted((root/'src').rglob('*.py'))}
    return json_hash({'protocol':p,'code':code,'data':{name:digest(root/name) for name in p['data']['sha256']},'model_sources':{f.name:digest(f) for f in sorted((root/'model_sources').glob('*.json'))},'bank_sha256':digest(root/'cache/development_bank.npz')})
def environment():
    packages={}
    for name in ['numpy','pandas','scipy','scikit-learn','joblib','torch','transformers','tokenizers','onnxruntime']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    return {'python':platform.python_version(),'platform':platform.platform(),'packages':packages}

def lock_environment(out,kind,extra=None):
    info=environment();names=['numpy','pandas','scipy','scikit-learn','joblib']
    if kind=='neural':names+=['torch','transformers','tokenizers']
    record={'python':info['python'],'packages':{n:info['packages'].get(n) for n in names},'details':extra or {}}
    path=Path(out)/f'{kind}_environment.json'
    if path.exists() and read_json(path)!=record:raise ValueError(f'{kind} environment differs within one run; do not mix teammate/package/GPU settings.')
    if not path.exists():write_json(path,record)

