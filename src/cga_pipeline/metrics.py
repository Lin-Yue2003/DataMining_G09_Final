import math
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,accuracy_score,f1_score,brier_score_loss

def metric_row(y,score,ids,budget=.2):
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float);ids=np.asarray(ids).astype(str)
    assert len(y)==len(score)==len(ids) and np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
    k=max(1,math.ceil(budget*len(y)));idx=np.lexsort((ids,-score))[:k];tp=int(y[idx].sum())
    return {'AP':float(average_precision_score(y,score)),'ROC_AUC':float(roc_auc_score(y,score)) if len(set(y))==2 else None,'accuracy':float(accuracy_score(y,score>=.5)),'macro_F1':float(f1_score(y,score>=.5,average='macro',zero_division=0)),'Brier':float(brier_score_loss(y,score)),'recall_at_20pct':tp/max(1,int(y.sum())),'precision_at_20pct':tp/k,'reviewed':k,'TP':tp,'n':len(y),'positive':int(y.sum())}

def paired_bootstrap(frame,a,b,B=2000,seed=6142):
    # frame contains one shared row/example with columns a,b,y,group_id,conversation_id,fold.
    # fold=0 for all rows in the final holdout, hence one aggregate AP, not five-fold mean.
    frame=frame.reset_index(drop=True);groups,gi=np.unique(frame.group_id,return_inverse=True);rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=B);results={}
    for name in [a,b]:
        aps=[];recalls=[]
        for _,part in frame.groupby('fold',sort=True):
            order=np.lexsort((part.conversation_id.to_numpy().astype(str),-part[name].to_numpy()))
            y=part.y.to_numpy()[order];s=part[name].to_numpy()[order];w=counts[:,gi[part.index.to_numpy()[order]]]
            pos=w*y;cp=np.cumsum(pos,axis=1);ca=np.cumsum(w,axis=1);ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
            inc=np.diff(np.column_stack([np.zeros(B),cp[:,ends]]),axis=1)
            aps.append((inc*cp[:,ends]/np.maximum(ca[:,ends],1)).sum(1)/np.maximum(pos.sum(1),1))
            k=np.ceil(.2*w.sum(1));take=np.clip(k[:,None]-(ca-w),0,w);recalls.append((take*y).sum(1)/np.maximum(pos.sum(1),1))
        results[name]=(np.mean(aps,axis=0),np.mean(recalls,axis=0))
    da=results[a][0]-results[b][0];dr=results[a][1]-results[b][1]
    return {'AP_CI_low':float(np.quantile(da,.025)),'AP_CI_high':float(np.quantile(da,.975)),'R20_CI_low':float(np.quantile(dr,.025)),'R20_CI_high':float(np.quantile(dr,.975)),'bootstrap_B':B,'scope':'conditional group bootstrap; no refit/search correction'}
