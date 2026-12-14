import argparse,shutil
from pathlib import Path
from .common import ROOT,read_json,digest
from .data import development
from .cv import run_lr,summarize,start_run,rebuild,select_champion
from .final_test import freeze_run,evaluate_final

def merge_runs(root,source_runs,target):
    out=start_run(root,target)
    for run in source_runs:
        src=Path(root)/'outputs'/run
        if read_json(src/'run.json')['fingerprint']!=read_json(out/'run.json')['fingerprint']:raise ValueError('Cannot merge different scientific fingerprints.')
        for name in ['lr_environment.json','neural_environment.json']:
            if not (src/name).exists():continue
            if (out/name).exists() and read_json(out/name)!=read_json(src/name):raise ValueError('Cannot merge inconsistent teammate environments.')
            shutil.copy2(src/name,out/name)
        for kind in ['lr','neural']:
            dest=out/f'{kind}_checkpoints';dest.mkdir(exist_ok=True)
            for file in (src/f'{kind}_checkpoints').glob('*.json'):
                if (dest/file.name).exists() and digest(dest/file.name)!=digest(file):raise ValueError('Overlapping model/fold checkpoint conflict: '+file.name)
                shutil.copy2(file,dest/file.name)
    rebuild(out,root);return summarize(root,target)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['verify','lr','neural','summary','select','freeze','final','merge','materialize']);p.add_argument('--root',default=str(ROOT));p.add_argument('--run',default='development_v6');p.add_argument('--models',nargs='*');p.add_argument('--folds',nargs='*',type=int);p.add_argument('--enable-training',action='store_true');p.add_argument('--enable-freeze',action='store_true');p.add_argument('--enable-final-test',action='store_true');p.add_argument('--enable-materialization',action='store_true');p.add_argument('--frozen-dir');p.add_argument('--release');p.add_argument('--holdout');p.add_argument('--raw');p.add_argument('--confirmation',default='');p.add_argument('--sources',nargs='*');a=p.parse_args();root=Path(a.root).resolve()
    if a.command=='verify':d,f=development(root);result={'development':len(d),'outer_folds':len(f),'test_status':'LOCKED; no holdout labels included'}
    elif a.command=='lr':result=run_lr(root,a.run,a.models,a.folds)
    elif a.command=='neural':
        from .neural import run_neural
        result=run_neural(root,a.run,a.enable_training,a.models)
    elif a.command=='summary':result=summarize(root,a.run)
    elif a.command=='select':result=select_champion(root,a.run)
    elif a.command=='merge':result=merge_runs(root,a.sources,a.run)
    elif a.command=='freeze':result=freeze_run(root,a.run,a.frozen_dir,a.enable_freeze)
    elif a.command=='materialize':
        from .custodian import materialize
        result=materialize(a.raw,a.holdout,root,a.frozen_dir,a.release,a.confirmation,a.enable_materialization)
    else:result=evaluate_final(root,a.frozen_dir,a.release,a.holdout,a.confirmation,a.enable_final_test)
    print(result)

if __name__=='__main__':main()
