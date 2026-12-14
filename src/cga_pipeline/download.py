import urllib.request
from pathlib import Path
from .common import ROOT,read_json,digest

def download_model(name,root=ROOT):
    root=Path(root);source=read_json(root/'model_sources'/f'{name}.json');folder=root/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    for row in source['files']:
        target=folder/Path(row['name']).name
        if target.exists() and digest(target)==row['sha256']:continue
        partial=target.with_suffix(target.suffix+'.partial')
        print('Downloading pinned model:',name,row['name'],flush=True)
        urllib.request.urlretrieve(row['url'],partial)
        if partial.stat().st_size!=row['bytes'] or digest(partial)!=row['sha256']:partial.unlink(missing_ok=True);raise ValueError('Model checksum mismatch')
        partial.replace(target)
    return folder

