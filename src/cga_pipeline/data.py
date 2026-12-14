import hashlib,json,re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from .common import ROOT,protocol,digest

TEXT_COLUMNS=['text1','text2']
GROUP_KEYS=['page_id','pair_id','prefix_hash','group_id']

def clean_text(text):
    text=re.sub(r'https?://\S+',' URL ',text)
    text=re.sub(r'\[WIKI_LINK:[^\]]*\]',' WIKI_LINK ',text)
    return re.sub(r'\s+',' ',text).strip()
def pair_key(a,b):return hashlib.sha256(json.dumps([str(a),str(b)],ensure_ascii=False).encode()).hexdigest()
def read_examples(path):
    return pd.DataFrame([json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()])
def development(root=ROOT):
    root=Path(root);p=protocol(root)
    for name,sha in p['data']['sha256'].items():
        if digest(root/name)!=sha:raise ValueError(f'Frozen data changed: {name}')
    d=read_examples(root/'data/examples.jsonl').reset_index(drop=True)
    assert len(d)==1016 and d.partition.eq('development').all() and d.y.value_counts().to_dict()=={0:508,1:508}
    manifest=pd.read_csv(root/'data/split_manifest.csv',dtype=str)
    ids=set(d.conversation_id);test_ids=set(manifest[manifest.partition=='LOCKED_TEST'].conversation_id)
    assert len(test_ids)==254 and ids.isdisjoint(test_ids)
    assert not d.conversation_id.duplicated().any()
    f=pd.read_csv(root/'data/cv_folds.csv',dtype={'conversation_id':str});byid={cid:i for i,cid in enumerate(d.conversation_id)};folds=[]
    for fold,part in f.groupby('outer_fold',sort=True):
        tr=np.array([byid[c] for c in part.loc[part.role=='train','conversation_id']]);va=np.array([byid[c] for c in part.loc[part.role=='validation','conversation_id']])
        assert len(tr)+len(va)==1016 and set(tr).isdisjoint(va)
        for key in GROUP_KEYS:assert set(d.iloc[tr][key]).isdisjoint(d.iloc[va][key]),key
        folds.append((int(fold),tr,va))
    assert len(folds)==5 and sorted(np.concatenate([va for _,_,va in folds]))==list(range(1016))
    return d,folds
def inner_folds(d,seed):
    splits=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=int(seed)).split(d[TEXT_COLUMNS],d.y,d.group_id))
    for tr,va in splits:
        for key in GROUP_KEYS:assert set(d.iloc[tr][key]).isdisjoint(d.iloc[va][key]),key
        assert d.iloc[tr].y.nunique()==2 and d.iloc[va].y.nunique()==2
    return splits
def validate_holdout(frame,root=ROOT):
    # Called only after the explicit final-test gate. Never call from development paths.
    d,_=development(root);m=pd.read_csv(Path(root)/'data/split_manifest.csv',dtype=str);expected=m[m.partition=='LOCKED_TEST'].set_index('conversation_id')
    assert len(frame)==254 and not frame.conversation_id.duplicated().any()
    assert set(frame.conversation_id)==set(expected.index) and frame.partition.eq('LOCKED_TEST').all()
    assert set(frame.y)=={0,1} and frame.y.value_counts().to_dict()=={0:127,1:127}
    for key in GROUP_KEYS:
        assert set(frame[key]).isdisjoint(d[key])
        for r in frame.itertuples():assert str(getattr(r,key))==str(expected.loc[r.conversation_id,key])
    for r in frame.itertuples():
        assert hashlib.sha256((r.text1.lower()+'\n'+r.text2.lower()).encode()).hexdigest()==r.prefix_hash
    return frame.reset_index(drop=True)

