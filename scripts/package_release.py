import hashlib,json,zipfile,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def included(p):
    return p.is_file() and not p.is_symlink() and not any(part in ['.git','.venv','venv','.ipynb_checkpoints','models','private','__pycache__','tfidf_training_only','paper2018_training_only'] for part in p.relative_to(ROOT).parts) and p.name!='SHA256SUMS.json' and p.suffix not in ['.onnx','.safetensors','.pt','.pyc']

def manifest():
    files=sorted(p for p in ROOT.rglob('*') if included(p));m={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (ROOT/'SHA256SUMS.json').write_text(json.dumps(m,ensure_ascii=False,indent=2));return files

if __name__=='__main__':
    files=manifest();target=ROOT.parent/'CGA_2018_Handoff_V6.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[ROOT/'SHA256SUMS.json']:z.write(p,arcname=str(Path(ROOT.name)/p.relative_to(ROOT)))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name,h in json.loads(z.read(ROOT.name+'/SHA256SUMS.json')).items():assert hashlib.sha256(z.read(ROOT.name+'/'+name)).hexdigest()==h
        assert not any('/private/' in name or '/models/' in name or name.endswith(('.onnx','.pt','.safetensors')) for name in z.namelist())
    shutil.copyfile(ROOT/'CGA_2018_Experiment_V6.ipynb',ROOT.parent/'CGA_2018_Experiment_V6.ipynb')
    shutil.copyfile(ROOT/'README.md',ROOT.parent/'CGA_V6_README.md')
    print('verified release',target.stat().st_size,'bytes',len(files),'files')
