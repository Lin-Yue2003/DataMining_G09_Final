import json,time,re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from joblib import parallel_backend
from threadpoolctl import threadpool_limits
from .common import ROOT,protocol,fingerprint,write_json,read_json,environment,lock_environment
from .data import development,inner_folds,TEXT_COLUMNS
from .features import activate_banks
from .models import build_model
from .metrics import metric_row,paired_bootstrap

def start_run(root,run_id):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',str(run_id)):raise ValueError('run_id must be a simple identifier, not a path.')
    root=Path(root);out=root/'outputs'/run_id;out.mkdir(parents=True,exist_ok=True);fp=fingerprint(root);path=out/'run.json'
    if path.exists():
        if read_json(path)['fingerprint']!=fp:raise ValueError('Run configuration/code/data changed. Use a NEW run_id and version the protocol; do not mix outputs.')
    else:write_json(path,{'run_id':run_id,'fingerprint':fp,'protocol_id':protocol(root)['protocol_id'],'environment':environment(),'final_test_evaluated':False})
    return out

def rebuild(out,root):
    out=Path(out)
    for kind in ['lr','neural']:
        checkpoints=sorted((out/f'{kind}_checkpoints').glob('*.json'));rows=[];metrics=[];logs=[]
        for path in checkpoints:
            x=read_json(path);rows+=x['predictions'];logs.append(x['tuning'])
            if 'metric' in x:metrics.append(x['metric'])
        if not rows:continue
        pred=pd.DataFrame(rows);assert not pred.duplicated(['model','conversation_id']).any()
        if kind=='neural':
            means=[];seeds=protocol(root)['neural']['seeds']
            for name in ['N0_JointFrozen','N1_JointFT']:
                part=pred[pred.model.isin([f'{name}__seed{s}' for s in seeds])]
                if len(part)!=1016*len(seeds):continue
                for key,p in part.groupby(['conversation_id','group_id','pair_id','fold','y']):
                    assert len(p)==len(seeds);means.append(dict(zip(['conversation_id','group_id','pair_id','fold','y'],key),model=name,score=float(p.score.mean()),partition='development_OOF'))
            pred=pd.concat([pred,pd.DataFrame(means)],ignore_index=True)
        pred.to_csv(out/f'{kind}_predictions.csv',index=False);write_json(out/f'{kind}_tuning.json',logs)
        if metrics:pd.DataFrame(metrics).to_csv(out/'lr_fold_metrics.csv',index=False)

def run_lr(root=ROOT,run_id='development_v6',model_ids=None,fold_ids=None):
    root=Path(root);p=protocol(root);out=start_run(root,run_id);d,folds=development(root);activate_banks([root/'cache/development_bank.npz'])
    lock_environment(out,'lr');(out/'lr_checkpoints').mkdir(exist_ok=True)
    names=model_ids or [n for n,s in p['models'].items() if s['family']=='lr']
    if any(p['models'][n]['family']!='lr' for n in names):raise ValueError('Use run_neural for neural IDs.')
    predpath=out/'lr_predictions.csv';metricpath=out/'lr_fold_metrics.csv'
    preds=[];records=[];logs=[]
    with threadpool_limits(limits=1),parallel_backend('threading',n_jobs=p['runtime']['jobs']):
        for fold,tr,va in folds:
            if fold_ids is not None and fold not in fold_ids:continue
            train=d.iloc[tr].reset_index(drop=True);inner=inner_folds(train,p['evaluation']['inner_seed_base']+fold)
            for name in names:
                checkpoint=out/'lr_checkpoints'/f'{name}_fold{fold}.json'
                if checkpoint.exists():
                    saved=read_json(checkpoint);assert len(saved['predictions'])==len(va)
                    records.append(saved['metric']);continue
                base,grid=build_model(name,root);t=time.monotonic()
                search=GridSearchCV(base,grid,cv=inner,scoring='average_precision',n_jobs=p['runtime']['jobs'],error_score='raise',refit=True)
                search.fit(train[TEXT_COLUMNS],train.y);score=search.predict_proba(d.iloc[va][TEXT_COLUMNS])[:,1]
                record={'model':name,'fold':fold,'seconds':time.monotonic()-t,**metric_row(d.iloc[va].y,score,d.iloc[va].conversation_id)};records.append(record)
                tuning={'model':name,'fold':fold,'selected':search.best_params_,'inner_AP':search.best_score_,'configs':[{'params':params,'inner_AP':float(v)} for params,v in zip(search.cv_results_['params'],search.cv_results_['mean_test_score'])]}
                predictions=[{'model':name,'fold':fold,'conversation_id':r.conversation_id,'group_id':r.group_id,'pair_id':r.pair_id,'y':r.y,'score':float(s),'partition':'development_OOF'} for r,s in zip(d.iloc[va].itertuples(),score)]
                write_json(checkpoint,{'metric':record,'predictions':predictions,'tuning':tuning});rebuild(out,root)
                print(name,'fold',fold,'AP',round(records[-1]['AP'],4),flush=True)
    rebuild(out,root);return pd.DataFrame(records)

def summarize(root=ROOT,run_id='development_v6'):
    out=start_run(root,run_id);rebuild(out,root);parts=[]
    for f in ['lr_predictions.csv','neural_predictions.csv']:
        if (out/f).exists():parts.append(pd.read_csv(out/f,dtype={'conversation_id':str,'group_id':str,'pair_id':str}))
    if not parts:raise ValueError('No predictions. Historical references are not new V6 experiments.')
    pred=pd.concat(parts,ignore_index=True);assert not pred.duplicated(['model','conversation_id']).any();records=[]
    d,outer=development(root);truth=d.set_index('conversation_id');fold_by={str(d.iloc[i].conversation_id):f for f,tr,va in outer for i in va}
    for row in pred.itertuples():
        assert row.conversation_id in truth.index and row.y==truth.loc[row.conversation_id,'y'] and str(row.group_id)==str(truth.loc[row.conversation_id,'group_id']) and row.fold==fold_by[row.conversation_id]
    for (name,fold),part in pred.groupby(['model','fold']):records.append({'model':name,'fold':fold,**metric_row(part.y,part.score,part.conversation_id)})
    f=pd.DataFrame(records);cols=['AP','ROC_AUC','recall_at_20pct','precision_at_20pct','accuracy','macro_F1','Brier']
    s=f.groupby('model')[cols].mean().add_suffix('_mean').join(f.groupby('model')[cols].std().add_suffix('_std')).join(f.groupby('model')[['TP','reviewed']].sum())
    s['completed_folds']=f.groupby('model').size();s['complete_1016']=pred.groupby('model').size().eq(1016)
    s=s.sort_values('AP_mean',ascending=False);s.to_csv(out/'summary.csv');f.to_csv(out/'all_fold_metrics.csv',index=False);pred.to_csv(out/'all_predictions.csv',index=False)
    comparisons=[];ref='B2_SER'
    if ref in s.index and bool(s.loc[ref,'complete_1016']):
        for name in s.index:
            if name==ref or not bool(s.loc[name,'complete_1016']) or '__seed' in name:continue
            wide=pred[pred.model.isin([name,ref])].pivot(index=['conversation_id','group_id','fold','y'],columns='model',values='score').reset_index()
            comparisons.append({'model':name,'reference':ref,'delta_AP':float(s.loc[name,'AP_mean']-s.loc[ref,'AP_mean']),'delta_R20':float(s.loc[name,'recall_at_20pct_mean']-s.loc[ref,'recall_at_20pct_mean']),**paired_bootstrap(wide,name,ref,B=protocol(root)['evaluation']['bootstrap_B'])})
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    return s

def select_champion(root=ROOT,run_id='development_v6'):
    p=protocol(root);s=summarize(root,run_id);required=p['campaign']['required_models']
    for name in required:
        if name not in s.index or not bool(s.loc[name,'complete_1016']) or s.loc[name,'completed_folds']!=5:raise ValueError(f'Incomplete registered campaign: {name}')
    for name in ['N0_JointFrozen','N1_JointFT']:
        for seed in p['neural']['seeds']:
            if f'{name}__seed{seed}' not in s.index or not bool(s.loc[f'{name}__seed{seed}','complete_1016']):raise ValueError('All registered neural seeds are required; never pick best seed.')
    ref=p['selection']['fallback'];eligible=[n for n in required if n!=ref and s.loc[n,'AP_mean']>=s.loc[ref,'AP_mean']+p['selection']['min_AP_gain'] and s.loc[n,'recall_at_20pct_mean']>=s.loc[ref,'recall_at_20pct_mean'] and s.loc[n,'TP']>=s.loc[ref,'TP']]
    if eligible:
        best=max(s.loc[n,'AP_mean'] for n in eligible);tied=[n for n in eligible if abs(s.loc[n,'AP_mean']-best)<=1e-6]
        champion=sorted(tied,key=lambda n:(-s.loc[n,'recall_at_20pct_mean'],p['selection']['complexity_order'].index(n)))[0]
    else:champion=ref
    decision={'champion':champion,'eligible':eligible,'fallback_used':not bool(eligible),'rule':p['selection'],'fingerprint':fingerprint(root)}
    write_json(Path(root)/'outputs'/run_id/'selection.json',decision);return decision
