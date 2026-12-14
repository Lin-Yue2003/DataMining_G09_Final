"""Joint MiniLM, matched frozen/finetuned heads; task training is opt-in."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel,AutoConfig
from tokenizers import Tokenizer
from sklearn.metrics import average_precision_score
from .common import ROOT,protocol,write_json,read_json,digest,json_hash,lock_environment
from .data import development,inner_folds
from .cv import start_run,rebuild
from .download import download_model

def deterministic(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def tokenize(frame,folder,max_tokens=509):
    t=Tokenizer.from_file(str(Path(folder)/'tokenizer.json'));t.no_padding();t.no_truncation();rows=[]
    for a,b in zip(frame.text1,frame.text2):
        aa=t.encode(a,add_special_tokens=False).ids;bb=t.encode(b,add_special_tokens=False).ids
        while len(aa)+len(bb)>max_tokens:
            (aa if len(aa)>=len(bb) else bb).pop()
        ids=[101]+aa+[102]+bb+[102];owner=[-1]+[0]*len(aa)+[-1]+[1]*len(bb)+[-1];types=[0]*(len(aa)+2)+[1]*(len(bb)+1)
        rows.append((ids,owner,types))
    return rows

def collate(rows,device='cpu'):
    n=max(len(x[0]) for x in rows);ids=torch.zeros(len(rows),n,dtype=torch.long);mask=torch.zeros_like(ids);owners=torch.full_like(ids,-1);types=torch.zeros_like(ids)
    for i,(seq,own,typ) in enumerate(rows):
        ids[i,:len(seq)]=torch.tensor(seq);mask[i,:len(seq)]=1;owners[i,:len(seq)]=torch.tensor(own);types[i,:len(seq)]=torch.tensor(typ)
    return {k:v.to(device) for k,v in {'input_ids':ids,'attention_mask':mask,'owners':owners,'token_type_ids':types}.items()}

class JointModel(nn.Module):
    def __init__(self,folder=None,train_encoder=True,dropout=.1,config=None):
        super().__init__()
        self.encoder=AutoModel.from_config(config) if config is not None else AutoModel.from_pretrained(folder,local_files_only=True)
        self.encoder.requires_grad_(train_encoder);self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(self.encoder.config.hidden_size*4,1))
    def features(self,batch):
        z=self.encoder(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],token_type_ids=batch['token_type_ids']).last_hidden_state
        pooled=[]
        for turn in [0,1]:
            mask=(batch['owners']==turn).to(z.dtype)
            pooled.append(F.normalize((z*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1),dim=1))
        a,b=pooled;return torch.cat([a,b,(a-b).abs(),a*b],dim=1)
    def forward(self,batch):return self.head(self.features(batch)).squeeze(1)

def predict(model,indices,tokens,device,frozen=None):
    model.eval();values=[]
    with torch.no_grad():
        for offset in range(0,len(indices),8):
            rows=np.asarray(indices[offset:offset+8])
            logits=model.head(frozen[rows].to(device)).squeeze(1) if frozen is not None else model(collate([tokens[i] for i in rows],device))
            values.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(values)

def choose_epoch(inner_curves):
    means=np.mean([[point['inner_AP'] for point in curve] for curve in inner_curves],axis=0)
    return int(np.argmax(means))+1,means

def fit(folder,tokens,y,tr,seed,train_encoder,epochs,cfg,device,va=None,frozen=None):
    deterministic(seed);model=JointModel(folder,train_encoder,cfg['head_dropout']).to(device)
    groups=[{'params':model.head.parameters(),'lr':cfg['head_lr']}]
    if train_encoder:groups.append({'params':model.encoder.parameters(),'lr':cfg['encoder_lr']})
    opt=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay']);rng=np.random.default_rng(seed);curves=[]
    for epoch in range(1,epochs+1):
        model.train();model.encoder.eval() # intentional, matched deterministic encoder forward
        order=rng.permutation(tr);loss_sum=0.
        for offset in range(0,len(order),cfg['batch_size']):
            batch=order[offset:offset+cfg['batch_size']];opt.zero_grad(set_to_none=True)
            for start in range(0,len(batch),cfg['micro_batch_size']):
                rows=batch[start:start+cfg['micro_batch_size']]
                logits=model(collate([tokens[i] for i in rows],device)) if train_encoder else model.head(frozen[rows].to(device)).squeeze(1)
                loss=F.binary_cross_entropy_with_logits(logits,torch.as_tensor(y[rows],dtype=torch.float32,device=device))
                (loss*len(rows)/len(batch)).backward();loss_sum+=float(loss.detach())*len(rows)
            nn.utils.clip_grad_norm_(model.parameters(),cfg['clip_grad_norm']);opt.step()
        point={'epoch':epoch,'train_loss':loss_sum/len(tr)}
        if va is not None:point['inner_AP']=float(average_precision_score(y[va],predict(model,va,tokens,device,frozen if not train_encoder else None)))
        curves.append(point)
    return model,curves

def prepare(root,device):
    root=Path(root);cfg=protocol(root)['neural'];folder=download_model('neural_minilm',root)
    source=read_json(root/'model_sources/neural_minilm.json')
    assert source['repository']==cfg['repository'] and source['revision']==cfg['revision']
    for row in source['files']:assert digest(folder/Path(row['name']).name)==row['sha256']
    d,_=development(root);tokens=tokenize(d,folder,cfg['max_total_content_tokens'])
    feature_key=json_hash({'source_sha256':digest(root/'model_sources/neural_minilm.json'),'development_sha256':digest(root/'data/examples.jsonl'),'representation':cfg['representation'],'max_content':cfg['max_total_content_tokens'],'encoder_dropout':False})
    target=root/f'cache/minilm_joint_{feature_key[:16]}.npy'
    if target.exists():frozen=np.load(target,allow_pickle=False)
    else:
        deterministic(42);m=JointModel(folder,False,cfg['head_dropout']).to(device);m.eval();vectors=[]
        with torch.no_grad():
            for start in range(0,len(tokens),8):vectors.append(m.features(collate(tokens[start:start+8],device)).cpu().numpy())
        frozen=np.concatenate(vectors);np.save(target,frozen);write_json(target.with_suffix('.json'),{'scope':'development first-two text only; label-free; no task adaptation','revision':cfg['revision'],'source_sha256':digest(root/'model_sources/neural_minilm.json'),'shape':list(frozen.shape)})
    assert frozen.shape==(1016,1536)
    return folder,tokens,torch.tensor(frozen)

def run_neural(root=ROOT,run_id='development_v6',enabled=False,model_ids=None):
    if not enabled:return 'SKIPPED: neural training disabled; no download, fit, or evaluation.'
    root=Path(root);p=protocol(root);cfg=p['neural'];device='cuda' if torch.cuda.is_available() else 'cpu'
    if cfg['require_cuda_for_full_training'] and device!='cuda':raise RuntimeError('Registered full neural campaign requires CUDA. No silent CPU/batch/epoch change; use a new versioned protocol for altered settings.')
    out=start_run(root,run_id);lock_environment(out,'neural',{'device':device,'GPU':torch.cuda.get_device_name(0) if device=='cuda' else 'CPU','precision':'FP32'});(out/'neural_checkpoints').mkdir(exist_ok=True)
    d,outer=development(root);folder,tokens,frozen=prepare(root,device);y=d.y.to_numpy()
    names=model_ids or ['N0_JointFrozen','N1_JointFT'];path=out/'neural_predictions.csv'
    rows=pd.read_csv(path,dtype={'conversation_id':str,'group_id':str,'pair_id':str}).to_dict('records') if path.exists() else []
    logs=read_json(out/'neural_tuning.json') if (out/'neural_tuning.json').exists() else []
    for fold,tr,va in outer:
        inner=inner_folds(d.iloc[tr].reset_index(drop=True),p['evaluation']['inner_seed_base']+fold)
        for name in names:
            train_encoder=p['models'][name]['train_encoder']
            for seed in cfg['seeds']:
                model_name=f'{name}__seed{seed}'
                checkpoint=out/'neural_checkpoints'/f'{model_name}_fold{fold}.json'
                if checkpoint.exists():assert len(read_json(checkpoint)['predictions'])==len(va);continue
                curves=[];started=time.monotonic()
                for a,b in inner:
                    model,curve=fit(folder,tokens,y,tr[a],seed,train_encoder,max(cfg['epochs']),cfg,device,va=tr[b],frozen=frozen);curves.append(curve);del model
                epoch,means=choose_epoch(curves)
                model,_=fit(folder,tokens,y,tr,seed,train_encoder,epoch,cfg,device,frozen=frozen)
                score=predict(model,va,tokens,device,None if train_encoder else frozen);del model
                predictions=[{'model':model_name,'fold':fold,'conversation_id':r.conversation_id,'group_id':r.group_id,'pair_id':r.pair_id,'y':r.y,'score':float(s),'partition':'development_OOF'} for r,s in zip(d.iloc[va].itertuples(),score)]
                tuning={'model':model_name,'fold':fold,'seed':seed,'selected_epoch':epoch,'mean_inner_AP':means.tolist(),'inner_curves':curves,'outer_validation_used_for_epoch':False,'seconds':time.monotonic()-started}
                write_json(checkpoint,{'predictions':predictions,'tuning':tuning});rebuild(out,root)
                print(model_name,'fold',fold,'epoch',epoch,flush=True)
    rebuild(out,root);return pd.read_csv(path,dtype={'conversation_id':str,'group_id':str,'pair_id':str})

def refit_final(name,root,out_folder):
    p=protocol(root);cfg=p['neural'];device='cuda' if torch.cuda.is_available() else 'cpu'
    if cfg['require_cuda_for_full_training'] and device!='cuda':raise RuntimeError('CUDA required for registered final neural refit')
    d,_=development(root);folder,tokens,frozen=prepare(root,device);inner=inner_folds(d,p['evaluation']['final_inner_seed']);records=[];paths=[]
    for seed in cfg['seeds']:
        curves=[]
        for tr,va in inner:
            model,curve=fit(folder,tokens,d.y.to_numpy(),tr,seed,p['models'][name]['train_encoder'],max(cfg['epochs']),cfg,device,va=va,frozen=frozen);curves.append(curve);del model
        epoch,means=choose_epoch(curves)
        model,_=fit(folder,tokens,d.y.to_numpy(),np.arange(len(d)),seed,p['models'][name]['train_encoder'],epoch,cfg,device,frozen=frozen)
        target=Path(out_folder)/f'{name}_seed{seed}.pt';torch.save(model.state_dict(),target);del model;paths.append(target.name)
        records.append({'seed':seed,'selected_epoch':epoch,'mean_inner_AP':means.tolist()})
    return {'kind':'neural','checkpoints':paths,'final_inner_selection':records,'source_revision':cfg['revision']}

def predict_final(spec,frame,root,folder):
    cfg=protocol(root)['neural'];modeldir=download_model('neural_minilm',root);tokens=tokenize(frame,modeldir,cfg['max_total_content_tokens']);device='cuda' if torch.cuda.is_available() else 'cpu';all_scores=[]
    for name in spec['checkpoints']:
        m=JointModel(modeldir,False,cfg['head_dropout']).to(device);m.load_state_dict(torch.load(Path(folder)/name,map_location=device,weights_only=True));all_scores.append(predict(m,np.arange(len(frame)),tokens,device));del m
    assert len(all_scores)==len(cfg['seeds']);return np.mean(all_scores,axis=0)
