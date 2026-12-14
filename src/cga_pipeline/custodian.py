"""Optional protected materialization; disabled by default and never run in this release."""
import collections,json,hashlib,os
from pathlib import Path
import pandas as pd
from .common import ROOT,write_json
from .data import clean_text,validate_holdout
from .final_test import authorize

RAW_SHA256='9318b834453bc9469cf028d299b8fb8bce2b310c7567eca21ec982d25bb58303'
def materialize(raw_path,target,root=ROOT,frozen_dir=None,release_path=None,confirmation='',enabled=False):
    if not enabled:return 'SKIPPED: sealed holdout not materialized or opened.'
    root=Path(root);authorize(root,Path(frozen_dir or root/'outputs/final_frozen'),release_path,confirmation)
    target=Path(target)
    if target.exists():raise FileExistsError('Never overwrite a sealed holdout file.')
    raw_path=Path(raw_path)
    if hashlib.sha256(raw_path.read_bytes()).hexdigest()!=RAW_SHA256:raise ValueError('Original 2018 source checksum differs; do not silently substitute the modern corpus.')
    m=pd.read_csv(root/'data/split_manifest.csv',dtype=str);locked=m[m.partition=='LOCKED_TEST'].set_index('conversation_id');allowed=set(locked.index)
    raw=json.loads(raw_path.read_text());items=[(i,u) for i,u in enumerate(raw) if str(u['root']) in allowed];del raw
    grouped=collections.defaultdict(list)
    for i,u in items:
        if not u.get('is_section_header',False):grouped[str(u['root'])].append((i,u))
    records=[]
    for cid in sorted(allowed):
        us=[u for i,u in sorted(grouped[cid],key=lambda x:(x[1]['timestamp'],x[0]))]
        assert len(us)>=3 and not any(u['awry_info']['comment_has_personal_attack'] for u in us[:2])
        y=int(any(u['awry_info']['comment_has_personal_attack'] for u in us[2:]));assert y==int(us[0]['awry_info']['conversation_has_personal_attack'])
        records.append({'conversation_id':cid,**locked.loc[cid].to_dict(),'text1':clean_text(us[0]['text']),'text2':clean_text(us[1]['text']),'y':y})
    frame=validate_holdout(pd.DataFrame(records),root);target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8') as f:
        for row in frame.to_dict('records'):f.write(json.dumps(row,ensure_ascii=False)+'\n')
    os.chmod(target,0o600)
    return {'path':str(target),'n':len(frame),'labels_not_printed':True,'note':'Keep with the test custodian; never attach this file to the development handoff archive.'}
