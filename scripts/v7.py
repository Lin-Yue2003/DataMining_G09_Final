"""V7: development only. Run with PYTHONPATH=src OPENBLAS_NUM_THREADS=1."""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectPercentile
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed, parallel_config
from compare_overlap import ROOT, inputs, digest
from cga_pipeline.paper2018 import pair_bootstrap

OUT=ROOT/'outputs/v7'
BASE=ROOT/'outputs/overlap_v1'
TARGET=.65
BLOCKS={'Pragmatic':np.r_[0:25,26:51], 'Toxic':np.array([25,51]),
        'ER':np.arange(52,76),'Joint':np.arange(76,1612)}
REF='ER24_JOINT'


def scale_blocks(n):
    weights=np.zeros(1612)
    for ix in BLOCKS.values():
        weights[ix]=1/np.sqrt(len(ix)*4)
    return weights*np.sqrt(n)


def fit(X,y,tr,va,params):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Features .* are constant')
        warnings.filterwarnings('ignore',category=RuntimeWarning,module='sklearn.feature_selection')
        Z=StandardScaler().fit(X[tr]).transform(X)
        pred={}
        for name,ix in [('P52',slice(52)),(REF,slice(52,None))]:
            c,p=params[name]
            sel=SelectPercentile(percentile=p).fit(Z[tr][:,ix],y[tr])
            lr=LogisticRegression(C=c,solver='liblinear',max_iter=3000,random_state=42)
            lr.fit(sel.transform(Z[tr][:,ix]),y[tr])
            pred[name]=lr.predict_proba(sel.transform(Z[va][:,ix]))[:,1]
        pred['Mean']=(pred['P52']+pred[REF])/2
        pred['Prior']=np.full(len(va),y[tr].mean())
        pred['ReplyTox']=expit(-X[va,51])
        pred['RF']=RandomForestClassifier(n_estimators=100,max_features='sqrt',
             min_samples_leaf=3,random_state=42,n_jobs=1).fit(X[tr],y[tr]).predict_proba(X[va])[:,1]
        # Pearson ranking on training pairs only; stable column order breaks ties.
        top=np.argsort(-np.abs(Z[tr].T@(y[tr]-y[tr].mean())),kind='stable')[:76]
        weights=scale_blocks(1)
        for name,ix,w in [('A',slice(None),1/np.sqrt(1612)),('B',top,1/np.sqrt(76)),
                          ('C',slice(None),weights)]:
            model=LogisticRegression(C=1,solver='lbfgs',fit_intercept=False,max_iter=500,tol=1e-7)
            model.fit(Z[tr][:,ix]*w,y[tr])
            pred[name]=model.predict_proba(Z[va][:,ix]*w)[:,1]
        # C coefficients in standardized units for validation permutation.
        coef=model.coef_[0]*weights
        return pd.DataFrame(pred,index=va),coef


def run(mode):
    pairs,splits,bank=inputs(mode)
    X=np.column_stack([bank['P52'],bank[REF]])
    y=pairs.y.to_numpy()
    saved={m:pd.read_csv(BASE/mode/(m+'.csv')) for m in ['P52',REF]}
    for frame in saved.values():
        assert frame.pair_id.equals(pairs.pair_id) and frame.y.equals(pairs.y)
    params=[]
    for f,tr,va in splits:
        params.append({})
        for m,t in saved.items():
            sub=t.iloc[va]
            assert sub.fold.eq(f).all() and len(sub[['C','percentile']].drop_duplicates())==1
            params[-1][m]=(float(sub.C.iloc[0]),int(sub.percentile.iloc[0]))
    with parallel_config(backend='loky',inner_max_num_threads=1):
        res=Parallel(n_jobs=5,verbose=5)(delayed(fit)(X,y,tr,va,p) for (_,tr,va),p in zip(splits,params))
    probs=pd.concat([r[0] for r in res]).sort_index()
    assert probs.index.equals(pairs.index) and np.isfinite(probs).all().all()
    for m,t in saved.items():
        np.testing.assert_array_equal(probs[m]>.5,t.pred)
    folder=OUT/mode
    folder.mkdir(exist_ok=True,parents=True)
    frame=pairs[['pair_id','group_id','y']].assign(fold=saved[REF].fold)
    rows=[]
    for name,p in probs.items():
        rows.append(frame.assign(model=name,score=p,correct_credit=((p>.5)==y).astype(int),brier=(p-y)**2))
    rows=pd.concat(rows,ignore_index=True)
    rows.to_csv(folder/'oof.csv',index=False)
    folds=rows.groupby(['model','fold'])[['correct_credit','brier']].mean()
    folds.to_csv(folder/'folds.csv')
    table=rows.groupby('model').agg(correct=('correct_credit','sum'),accuracy=('correct_credit','mean'),brier=('brier','mean'))
    for metric,col in [('acc','correct_credit'),('brier','brier')]:
        g=folds[col].groupby(level=0)
        table[metric+'_mean']=g.mean()
        table[metric+'_sd']=g.std()
    table['meets_65']=table.accuracy>=TARGET
    table.to_csv(folder/'summary.csv')
    print(mode,table,flush=True)
    pd.DataFrame([pair_bootstrap(rows,m,r) for m in ['Mean','C'] for r in [REF,'P52','RF','A','B']]).to_csv(folder/'ci.csv',index=False)
    if mode=='grouped5':
        np.save(folder/'coef.npy',np.stack([r[1] for r in res]))


if __name__=='__main__':
    assert digest(ROOT/'cache/development_bank.npz')=='3311b5ba58a36482740527b694791a4a9d4f2b3025e0249b479d60cbf42a3c9b'
    for mode in ['grouped5','lopo']:
        run(mode)
