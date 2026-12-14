"""Explicit freeze/release/one-shot workflow. Actual holdout is not distributed."""
import os,time,json,shutil
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits
from .common import ROOT,protocol,read_json,write_json,digest,fingerprint,environment
from .data import development,inner_folds,TEXT_COLUMNS,read_examples,validate_holdout
from .features import activate_banks
from .models import build_model
from .metrics import metric_row,paired_bootstrap
from .cv import select_champion

def freeze_run(root=ROOT,run_id='development_v6',frozen_dir=None,enabled=False):
    if not enabled:return 'SKIPPED: final refit/freeze disabled.'
    root=Path(root);p=protocol(root);decision=select_champion(root,run_id);champion=decision['champion']
    folder=Path(frozen_dir or root/'outputs/final_frozen')
    if folder.exists() and any(folder.iterdir()):raise FileExistsError('Freeze directory is not empty; never overwrite a frozen experiment.')
    folder.mkdir(parents=True,exist_ok=True)
    panel=list(dict.fromkeys(p['final_test']['base_panel']+[champion]))
    if champion.startswith('N') and 'N0_JointFrozen' not in panel:panel.append('N0_JointFrozen')
    d,_=development(root);activate_banks([root/'cache/development_bank.npz']);specs={}
    for name in panel:
        if p['models'][name]['family']=='neural':
            from .neural import refit_final
            specs[name]=refit_final(name,root,folder)
        else:
            base,grid=build_model(name,root)
            search=GridSearchCV(base,grid,cv=inner_folds(d,p['evaluation']['final_inner_seed']),scoring='average_precision',n_jobs=1,error_score='raise',refit=True)
            with threadpool_limits(limits=1):search.fit(d[TEXT_COLUMNS],d.y)
            path=folder/f'{name}.joblib';joblib.dump(search.best_estimator_,path)
            specs[name]={'kind':'lr','artifact':path.name,'selected':search.best_params_,'final_inner_AP':search.best_score_}
    evidence=folder/'selection_evidence';evidence.mkdir()
    for name in ['all_predictions.csv','summary.csv','paired_comparisons.csv','selection.json','run.json','lr_environment.json','neural_environment.json']:
        source=root/'outputs'/run_id/name
        if source.exists():shutil.copy2(source,evidence/name)
    shutil.copy2(root/'configs/protocol.json',evidence/'protocol.json')
    artifacts={str(f.relative_to(folder)):digest(f) for f in folder.rglob('*') if f.is_file()}
    write_json(folder/'freeze.json',{'status':'FROZEN_NOT_TESTED','protocol_id':p['protocol_id'],'fingerprint':fingerprint(root),'run_id':run_id,'champion':champion,'panel':panel,'models':specs,'artifacts':artifacts,'decision':decision,'environment':environment(),'frozen_utc':pd.Timestamp.now(tz='UTC').isoformat(),'test_accessed':False})
    return {'freeze_file':str(folder/'freeze.json'),'freeze_sha256':digest(folder/'freeze.json'),'panel':panel,'next':'Custodian reviews this concrete frozen panel and creates an explicit RELEASED file from the LOCKED example. Final evaluation remains disabled.'}

def authorize(root,folder,release_path,confirmation):
    root=Path(root);folder=Path(folder);p=protocol(root)
    if confirmation!=p['final_test']['confirmation_phrase']:raise PermissionError('Final-test confirmation phrase is missing.')
    release=read_json(release_path)
    if release.get('status')!='RELEASED' or not release.get('approved_by','').strip() or not release.get('approved_at','').strip():raise PermissionError('Final test is LOCKED: named custodian release required after concrete freeze review.')
    freeze_path=folder/'freeze.json'
    if release.get('freeze_sha256')!=digest(freeze_path):raise PermissionError('Release does not match the exact freeze.json hash.')
    frozen=read_json(freeze_path)
    if frozen['fingerprint']!=fingerprint(root):raise PermissionError('Scientific code/protocol/data/source manifest changed after freeze.')
    for name,sha in frozen['artifacts'].items():
        if digest(folder/name)!=sha:raise PermissionError('Frozen artifact changed: '+name)
    return frozen

def consume_once(folder,freeze_hash):
    path=Path(folder)/'FINAL_TEST_CONSUMED.json'
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as f:json.dump({'state':'STARTED','freeze_sha256':freeze_hash,'started_utc':pd.Timestamp.now(tz='UTC').isoformat(),'automatic_retry_allowed':False},f,indent=2)
    return path

def evaluate_final(root=ROOT,frozen_dir=None,release_path=None,holdout_path=None,confirmation='',enabled=False):
    if not enabled:return 'SKIPPED: final test remains locked. No holdout path was opened.'
    root=Path(root);folder=Path(frozen_dir or root/'outputs/final_frozen')
    frozen=authorize(root,folder,release_path,confirmation)
    guard=consume_once(folder,digest(folder/'freeze.json')) # consumed BEFORE any holdout read/prediction
    try:
        frame=validate_holdout(read_examples(holdout_path),root);holdout_sha=digest(holdout_path)
        from .extractors import extract_bank
        bank=extract_bank(frame[TEXT_COLUMNS],folder/'holdout_label_free_bank.npz',root)
        activate_banks([root/'cache/development_bank.npz',bank]);predictions=[];results=[]
        for name in frozen['panel']:
            spec=frozen['models'][name]
            if spec['kind']=='lr':
                model=joblib.load(folder/spec['artifact']);score=model.predict_proba(frame[TEXT_COLUMNS])[:,1]
            else:
                from .neural import predict_final
                score=predict_final(spec,frame[TEXT_COLUMNS],root,folder)
            results.append({'model':name,**metric_row(frame.y,score,frame.conversation_id)})
            for r,s in zip(frame.itertuples(),score):predictions.append({'model':name,'conversation_id':r.conversation_id,'group_id':r.group_id,'y':int(r.y),'score':float(s),'fold':0,'partition':'FINAL_TEST_ONCE'})
        result=pd.DataFrame(results);pred=pd.DataFrame(predictions);result.to_csv(folder/'final_metrics.csv',index=False);pred.to_csv(folder/'final_predictions.csv',index=False)
        comparisons=[];ref='B2_SER'
        for name in frozen['panel']:
            if name==ref:continue
            wide=pred[pred.model.isin([name,ref])].pivot(index=['conversation_id','group_id','fold','y'],columns='model',values='score').reset_index()
            comparisons.append({'model':name,'reference':ref,'delta_AP':float(result.set_index('model').loc[name,'AP']-result.set_index('model').loc[ref,'AP']),**paired_bootstrap(wide,name,ref,B=protocol(root)['evaluation']['bootstrap_B'])})
        pd.DataFrame(comparisons).to_csv(folder/'final_paired_comparisons.csv',index=False)
        write_json(guard,{'state':'COMPLETED','freeze_sha256':digest(folder/'freeze.json'),'holdout_sha256':holdout_sha,'panel':frozen['panel'],'champion_chosen_before_test':frozen['champion'],'completed_utc':pd.Timestamp.now(tz='UTC').isoformat(),'automatic_retry_allowed':False})
        write_json(folder/'final_report_manifest.json',{'AP_scope':'one aggregate heldout AP over 254 examples; do not average with development folds','threshold':.5,'budget':.2,'reviewed_expected':51,'test_is_not_model_selection':True,'environment':environment()})
        return result
    except Exception as e:
        write_json(guard,{'state':'FAILED_REQUIRES_CUSTODIAN_REVIEW','error_type':type(e).__name__,'freeze_sha256':digest(folder/'freeze.json'),'automatic_retry_allowed':False})
        raise

