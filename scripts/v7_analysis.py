"""Development-only effects, slices, paired uncertainty and slide tables."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from v7 import OUT,ROOT,REF,BLOCKS,inputs,pair_bootstrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze():
    pairs,splits,bank=inputs('grouped5')
    X=np.column_stack([bank['P52'],bank[REF]])
    y=pairs.y.to_numpy()
    with np.load(ROOT/'cache/overlap52.npz') as z:
        cols=[f't{t}_{k.replace("feature_politeness_","").replace("==","")}' for t in [1,2] for k in z['columns']]
        miss=pd.Series(z['prompt_missing'].any(axis=1),index=z['ids'])
    cols += [f't{t}_{k}_{op}' for t in [1,2] for k in ['frustration','disapproval','curiosity','appreciation'] for op in ['avg','max']]
    cols += 'addresses agrees challenges personalizes resolves ack_then_disagree evades cosine'.split()
    cols += [f'joint_{i}' for i in range(1536)]
    coef=np.load(OUT/'grouped5/coef.npy')
    rng=np.random.default_rng(6142)
    parts=np.zeros_like(X)
    for f,tr,va in splits:
        parts[va]=StandardScaler().fit(X[tr]).transform(X[va])*coef[f]
    logit=parts.sum(axis=1)
    group=np.stack([parts[:,ix].sum(axis=1) for ix in BLOCKS.values()],axis=1)
    allparts=np.column_stack([parts,group])
    loss=(expit(logit)-y)**2
    delta=np.zeros_like(allparts)
    for f,_,va in splits:
        for _ in range(20):
            shuffled=logit[va,None]-allparts[va]+allparts[rng.permutation(va)]
            delta[va]+=((expit(shuffled)-y[va,None])**2-loss[va,None])/20
    ids=np.unique(pairs.group_id,return_inverse=True)[1]
    n=len(set(ids))
    counts=rng.multinomial(n,np.full(n,1/n),size=2000)[:,ids]
    low,high=np.quantile((counts/counts.sum(axis=1,keepdims=True))@delta,[.025,.975],axis=0)
    # Positive X means right exceeds left. Orient EDA so positive r indicates right attacks.
    Z=StandardScaler().fit_transform(X)
    r=Z.T@(1-2*y)/len(y)
    effects=pd.DataFrame(dict(feature=cols+list(BLOCKS),r_right=np.r_[r,[np.nan]*4],
        beta_left=np.r_[coef.mean(axis=0),[np.nan]*4],brier_increase=delta.mean(axis=0),lo=low,hi=high))
    effects.to_csv(OUT/'effects.csv',index=False)
    print(effects.tail(4))
    key=[25,51,61,63,67,71]
    print(effects.iloc[key])
    corr=pd.DataFrame(X[:,key],columns=[cols[i] for i in key]).corr()
    corr.to_csv(OUT/'correlation.csv')
    missing=(pairs.c0.map(miss)|pairs.c1.map(miss)).to_numpy()
    fig,ax=plt.subplots(figsize=(8,4.1),layout='constrained')
    # Signed reply toxicity by quartile; label from the frozen development set.
    q=pd.DataFrame({'diff':X[:,51],'attack':1-y}).groupby(pd.qcut(X[:,51],4),observed=True).agg(
        share=('attack','mean'),n=('attack','size'),avg=('diff','mean'))
    q.to_csv(OUT/'eda.csv')
    print(q)
    ax.bar(np.arange(len(q)),100*q.share,color='#186d7a',width=.64)
    ax.set_xticks(np.arange(len(q)),[f'{v:+.3f}' for v in q.avg],fontsize=13)
    ax.set(xlabel='Mean reply toxicity difference (right minus left)',ylabel='Right conversation attacks (%)',ylim=(0,100))
    ax.set_title('Which conversation later turns hostile?',fontsize=17)
    ax.axhline(50,color='#455769',linestyle='--')
    for i,v in enumerate(q.share):
        ax.text(i,v*100+2,f'{v:.1%}',ha='center',fontsize=14)
    fig.savefig(OUT/'eda.png',dpi=200)
    for mode in ['grouped5','lopo']:
        folder=OUT/mode
        rows=pd.read_csv(folder/'oof.csv',dtype={'group_id':str})
        table=rows.pivot(index='pair_id',columns='model',values='score').loc[pairs.pair_id]
        assert len(table)==464 and table.notna().all().all()
        np.testing.assert_allclose(table.Mean,(table.P52+table[REF])/2)
        if mode=='grouped5':
            np.testing.assert_allclose(expit(logit),table.C)
        rows['missing_prompt']=rows.pair_id.map(dict(zip(pairs.pair_id,missing)))
        rows.groupby(['missing_prompt','model']).agg(n=('y','size'),acc=('correct_credit','mean'),brier=('brier','mean')).to_csv(folder/'slices.csv')
        err=pairs[['pair_id','y']].assign(p_left=table.C.values,error=np.abs(table.C.values-y))
        err.nlargest(3,'error').to_csv(folder/'errors.csv',index=False)
        print(mode,err.nlargest(3,'error'))
        if mode=='grouped5':
            for i in err.nlargest(3,'error').index:
                print(i,group[i].round(2),X[i,51].round(3))
        pd.DataFrame([pair_bootstrap(rows,'C','Mean')]).to_csv(folder/'fusion_gap.csv',index=False)


if __name__=='__main__':
    analyze()
