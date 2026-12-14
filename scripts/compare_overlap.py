"""Matched development comparison. Reuse train-only transforms across C."""
import sys
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectPercentile
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from cga_pipeline.common import ROOT, digest
from cga_pipeline.data import development
from cga_pipeline.paper2018 import matched_pairs, settings, outer_splits, PairFeatures, pair_bootstrap


def inputs(mode):
    d, folds = development()
    path = ROOT/'cache/overlap52.npz'
    if digest(path) != '4c2a327fa6cf0dbea488d92165ac9c983a1e70fafc87cd77e2c44dd63f851b64':
        raise ValueError('Unverified overlap bank')
    with np.load(path) as z:
        ids, v = z['ids'], z['values']
    sub = d[d.conversation_id.isin(ids)]
    assert len(sub)==len(set(ids))==len(ids)==928 and v.shape==(928,2,26)
    assert np.isfinite(v).all() and sub.page_id.nunique()==425
    pairs = matched_pairs(sub)
    splits = outer_splits(d,pairs,mode,folds)
    idx = pd.Index(ids)
    delta = v[idx.get_indexer(pairs.c1)]-v[idx.get_indexer(pairs.c0)]
    X = {k:delta[:,:,sl].reshape(len(pairs),-1) for k,sl in
         [('P52',slice(None)),('P50',slice(25)),('Polite38',slice(19)),
          ('Prompt12',slice(19,25)),('Toxic2',slice(25,None))]}
    for name in ['ER24','ER24_JOINT']:
        X[name] = PairFeatures('PAIR_'+name).fit_transform(pairs).astype(float)
    return pairs,splits,X


def grid_scores(A,B,y_train,y_val,cs,cfg):
    # Same dense L2 solver as sklearn 1.8 LogisticRegression. Avoid repeated
    # estimator input validation for hundreds of thousands of tiny fits.
    from sklearn.svm import _liblinear
    _liblinear.set_verbosity_wrap(0)
    seed = np.random.RandomState(cfg['random_state']).randint(np.iinfo('i').max)
    target = y_train.astype(np.float64)
    weights = np.ones(len(target))
    scores = []
    for c in cs:
        coef,it = _liblinear.train_wrap(A,target,False,0,1e-4,1.,c,np.ones(2),
                                        cfg['max_iter'],seed,.1,weights)
        if it.max() >= cfg['max_iter']:
            raise RuntimeError('Liblinear did not converge')
        scores.append(np.mean(((B @ coef[0,:-1]+coef[0,-1])>0)==y_val))
    return scores


def fit_fold(X,y,tr,va,cfg):
    def lr(c):
        return LogisticRegression(C=c,solver=cfg['solver'],random_state=cfg['random_state'],max_iter=cfg['max_iter'])
    cs, ps = cfg['C'], cfg['percentiles']
    scores = np.zeros((len(cs),len(ps)))
    for a,b in StratifiedKFold(3).split(X[tr],y[tr]):
        i,j = tr[a],tr[b]
        scaler = StandardScaler().fit(X[i])
        train,val = scaler.transform(X[i]),scaler.transform(X[j])
        selector = SelectPercentile().fit(train,y[i])
        cache = {}
        for k,p in enumerate(ps):
            mask = selector.set_params(percentile=p).get_support()
            if not mask.any():
                raise ValueError('Empty selection')
            key = mask.tobytes()
            if key not in cache:
                A,B = np.ascontiguousarray(train[:,mask]),np.ascontiguousarray(val[:,mask])
                cache[key] = grid_scores(A,B,y[i],y[j],cs,cfg)
            scores[:,k] += cache[key]
    # Official ParameterGrid sorts featselect before logreg on ties.
    pi,ci = np.unravel_index((scores.T/3).argmax(),scores.T.shape)
    sc = StandardScaler().fit(X[tr])
    train = sc.transform(X[tr])
    sel = SelectPercentile(percentile=ps[pi]).fit(train,y[tr])
    pred = lr(cs[ci]).fit(sel.transform(train),y[tr]).predict(sel.transform(sc.transform(X[va])))
    return pred,cs[ci],ps[pi]


def worker(X,y,tr,va,cfg):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Features .* are constant')
        warnings.filterwarnings('ignore',category=RuntimeWarning,module='sklearn.feature_selection')
        return fit_fold(X,y,tr,va,cfg)


def run(mode,models,jobs=6):
    pairs,splits,X = inputs(mode)
    out = ROOT/'outputs/overlap_v1'/mode
    out.mkdir(exist_ok=True,parents=True)
    cfg = settings()
    y = pairs.y.to_numpy()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        for name in models:
            if name=='Toxic2':
                # sklearn drops all columns below 50% for a two-column input.
                cfg = dict(settings(),percentiles=[50,100])
            else:
                cfg = settings()
            results = Parallel(n_jobs=jobs,verbose=5)(delayed(worker)(X[name],y,tr,va,cfg) for _,tr,va in splits)
            parts = []
            for (fold,_,va),(pred,c,p) in zip(splits,results):
                part = pairs.iloc[va][['pair_id','group_id','y']].copy()
                parts.append(part.assign(model=name,fold=fold,pred=pred,C=c,percentile=p,correct_credit=(pred==y[va]).astype(int)))
            rows = pd.concat(parts).sort_index()
            assert rows.index.tolist()==list(range(464))
            rows.to_csv(out/(name+'.csv'),index=False)
            print(name,rows.correct_credit.sum(),flush=True)


def summarize(mode,models):
    out = ROOT/'outputs/overlap_v1'/mode
    rows = pd.concat([pd.read_csv(out/(name+'.csv'),dtype={'pair_id':str,'group_id':str}) for name in models])
    assert rows.groupby('pair_id').fold.nunique().eq(1).all()
    table = rows.groupby('model').correct_credit.agg(['sum','size','mean'])
    table.to_csv(out/'summary.csv')
    print(table)
    pd.DataFrame([pair_bootstrap(rows,m,r) for m in models if m.startswith('ER') for r in ['P52','P50']]).to_csv(out/'comparison.csv',index=False)


if __name__=='__main__':
    mode = sys.argv[1]
    names = sys.argv[2:] or ['P52','P50','ER24','ER24_JOINT']
    run(mode,names)
    if {'P52','P50'} <= set(names):
        summarize(mode,names)
