"""Extract only verified development prefixes from the archived Cornell release."""
import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
from cga_pipeline.common import ROOT, digest
from cga_pipeline.data import clean_text, development

ZIP_SHA = '84e2d1ac60a3269251b5e175e549fc65cec875fdc926f99172b5b70d3ca1b122'
BASE = 'conversations-gone-awry-corpus/'
VEC = BASE + 'vect_info.prompt_types__prompt_dists.6.'


def build(path):
    from convokit.politeness_collections.politeness_api.features import politeness_strategies as api
    if digest(Path(api.__file__)) != '07a91e093111806c7ecbef46db04c1c7dac64b5ee15f92f68c4496e2e7d8ebec':
        raise ValueError('Requires ConvoKit 5.0.0 politeness API')
    if digest(Path(path)) != ZIP_SHA:
        raise ValueError('Unexpected Cornell archive')
    d, _ = development()
    targets = {}
    for r in d.itertuples():
        for uid, text in [(r.first_id,r.text1),(r.second_id,r.text2)]:
            assert targets.setdefault(uid,text) == text
    features = {}
    with zipfile.ZipFile(path) as z:
        keys = z.read(VEC+'keys').decode().splitlines()
        mat = np.load(io.BytesIO(z.read(VEC+'npy')))
        assert mat.shape == (len(keys),6) and len(set(keys)) == len(keys)
        dist = dict(zip(keys,mat))
        for line in z.open(BASE+'utterances.jsonl'):
            u = json.loads(line)
            uid = u['id']
            if uid not in targets or clean_text(u['text']) != targets[uid]:
                continue
            meta = u['meta']
            assert uid not in features and not meta['is_section_header']
            parses = [s['toks'] for s in meta['parsed']]
            for sent in parses:
                for tok in sent:
                    tok['tok'] = tok['tok'].lower()
            pol, _ = api.get_politeness_strategy_features(parses)
            names = sorted(k for k in pol if 'HASNEGATIVE' not in k and 'HASPOSITIVE' not in k)
            assert len(names) == 19
            features[uid] = [pol[k] for k in names] + list(dist.get(uid,np.ones(6))) + [float(meta['toxicity'])]
    available = d.first_id.isin(features) & d.second_id.isin(features)
    keep = d[available.groupby(d.pair_id).transform('all')]
    values = np.array([[features[r.first_id],features[r.second_id]] for r in keep.itertuples()])
    assert np.isfinite(values).all() and ((values[:,:,25]>=0)&(values[:,:,25]<=1)).all()
    cols = names + ['prompt_'+str(i) for i in range(6)] + ['toxicity']
    ids = list(keep.first_id)+list(keep.second_id)
    print(len(features),len(keep)//2,keep.page_id.nunique(),sum(i not in dist for i in ids))
    np.savez_compressed(ROOT/'cache/overlap52.npz',ids=np.array(keep.conversation_id.tolist()),
                        values=values,columns=np.array(cols),prompt_missing=np.array([i not in dist for i in ids]).reshape(2,-1).T)


if __name__ == '__main__':
    build(sys.argv[1])
