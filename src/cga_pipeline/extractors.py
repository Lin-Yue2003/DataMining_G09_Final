"""Label-free frozen feature extraction for future authorized holdout use."""
import re
from pathlib import Path
import numpy as np
from scipy.special import softmax,expit
from tokenizers import Tokenizer
import onnx,onnxruntime as ort
from .download import download_model
from .common import ROOT,read_json
from .data import pair_key

RELATIONS=[
 'The second message directly addresses the question or concern in the first message.',
 'The second message agrees with the main point of the first message.',
 'The second message challenges the claim made in the first message.',
 'The second message shifts the discussion from the issue to criticism of the other person.',
 'The second message offers a constructive way to resolve the disagreement.',
 "The second message acknowledges the first speaker's point before disagreeing.",
 'The second message avoids engaging with the main point of the first message.']
GROUPS=[['anger','annoyance'],['disapproval','disgust'],['curiosity','confusion'],['gratitude','admiration']]
HIDDEN='/deberta/encoder/layer.11/output/LayerNorm/Add_1_output_0'
def units(text):
    candidates=[];start=0;salience=re.compile(r'\b(?:you|your|wrong|why|no|not|never|thanks?|sorry|please|agree|disagree|source|evidence|understand|obvious|always)\b|[?!]',re.I)
    for m in list(re.finditer(r'(?<=[.!?;])\s+|\n+|(?=\b(?:but|however)\b)',text,re.I))+[None]:
        end=m.start() if m else len(text);clean=text[start:end].strip()
        if clean:candidates.append(clean)
        if m:start=m.end()
    if not candidates:return [text]
    idx=[0]
    if len(candidates)>1:idx.append(len(candidates)-1)
    if len(candidates)>2:idx.append(max(range(1,len(candidates)-1),key=lambda i:(len(salience.findall(candidates[i])),i)))
    return [candidates[i] for i in sorted(idx)]
def tokeniser(folder):
    t=Tokenizer.from_file(str(Path(folder)/'tokenizer.json'));t.no_padding();t.no_truncation();return t
def session(folder,hidden=False):
    path=Path(folder)/'model.onnx'
    if hidden:
        dest=Path(folder)/'with_hidden.onnx'
        if not dest.exists():
            m=onnx.load(path);assert any(HIDDEN in n.output for n in m.graph.node)
            m.graph.output.append(onnx.helper.make_tensor_value_info(HIDDEN,onnx.TensorProto.FLOAT,['batch','sequence',384]));onnx.checker.check_model(m);onnx.save(m,dest)
        path=dest
    o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
    return ort.InferenceSession(str(path),sess_options=o,providers=['CPUExecutionProvider'])
def feed(sequences,pad=0):
    n=max(map(len,sequences));ids=np.full((len(sequences),n),pad,dtype=np.int64);mask=np.zeros_like(ids)
    for i,seq in enumerate(sequences):ids[i,:len(seq)]=seq;mask[i,:len(seq)]=1
    return {'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)}
def infer_sequences(sequences,sess,pad=0,pool=False,output=None):
    result=[None]*len(sequences);order=sorted(range(len(sequences)),key=lambda i:len(sequences[i]))
    for start in range(0,len(order),16):
        rows=order[start:start+16];f=feed([sequences[i] for i in rows],pad);z=sess.run([output] if output else None,{p.name:f[p.name] for p in sess.get_inputs()})[0]
        if pool:
            z=(z*f['attention_mask'][:,:,None]).sum(1)/np.maximum(f['attention_mask'].sum(1,keepdims=True),1)
            z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        for j,i in enumerate(rows):result[i]=z[j]
    return np.asarray(result,dtype=np.float32)

def extract_bank(frame,target,root=ROOT):
    # Hard allowlist: extra IDs, labels, annotations and future text are discarded.
    text=frame[['text1','text2']].copy();comments=sorted(set(text.text1)|set(text.text2));keys=np.array([pair_key(a,b) for a,b in zip(text.text1,text.text2)])
    mini=download_model('minilm',root);mt=tokeniser(mini);ms=session(mini)
    embs=infer_sequences([mt.encode(t).ids[:1]+mt.encode(t,add_special_tokens=False).ids[:254]+[102] for t in comments],ms,pool=True)
    lookup=dict(zip(comments,embs));S=np.array([np.r_[lookup[a],lookup[b]] for a,b in zip(text.text1,text.text2)]);del ms
    emo=download_model('emotion',root);et=tokeniser(emo);es=session(emo);cfg=read_json(emo/'config.json');label={v:int(k) for k,v in cfg['id2label'].items()}
    selected={t:units(t) for t in comments};clauses=sorted({c for t in comments for c in selected[t]})
    logits=infer_sequences([[0]+et.encode(c,add_special_tokens=False).ids[:126]+[2] for c in clauses],es,pad=cfg['pad_token_id']);scores=expit(logits)
    grouped=np.column_stack([scores[:,[label[n] for n in names]].max(1) for names in GROUPS]);byclause=dict(zip(clauses,grouped));turns={}
    for t in comments:
        z=np.stack([byclause[c] for c in selected[t]]);turns[t]=np.column_stack([z.mean(0),z.max(0)]).ravel()
    E=np.array([np.r_[turns[a],turns[b]] for a,b in zip(text.text1,text.text2)]);del es
    nli=download_model('nli_fp32',root);nt=tokeniser(nli);ns=session(nli,hidden=True)
    def clip(s,n):return nt.decode(nt.encode(s,add_special_tokens=False).ids[:n],skip_special_tokens=False)
    contexts=[f'First message: {clip(" ".join(selected[a]),80)}\nSecond message: {clip(" ".join(selected[b]),80)}' for a,b in zip(text.text1,text.text2)]
    nt.enable_truncation(max_length=224,strategy='longest_first')
    requests=[nt.encode(c,h).ids for c in contexts for h in RELATIONS]
    relation=softmax(infer_sequences(requests,ns,output='logits'),axis=1).reshape(len(text),7,3)[:,:,1];nt.no_truncation()
    R=np.column_stack([relation,(S[:,:384]*S[:,384:]).sum(1)])
    tokens=[]
    for a,b in zip(text.text1,text.text2):
        aa=nt.encode(a,add_special_tokens=False).ids;bb=nt.encode(b,add_special_tokens=False).ids
        while len(aa)+len(bb)>509:(aa if len(aa)>=len(bb) else bb).pop()
        tokens.append((aa,bb))
    representations={}
    for mode in ['Ind','Joint']:
        seq=[];owners=[];indices=[]
        for i,(a,b) in enumerate(tokens):
            parts=[([1]+a+[2]+b+[2],[-1]+[0]*len(a)+[-1]+[1]*len(b)+[-1])] if mode=='Joint' else [([1]+a+[2],[-1]+[0]*len(a)+[-1]),([1]+b+[2],[-1]+[1]*len(b)+[-1])]
            for ids,owner in parts:seq.append(ids);owners.append(owner);indices.append(i)
        h=np.zeros((len(text),2,384),dtype=np.float32);order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
        for start in range(0,len(order),12):
            rows=order[start:start+12];f=feed([seq[i] for i in rows]);z=ns.run([HIDDEN],{p.name:f[p.name] for p in ns.get_inputs()})[0]
            for j,idx in enumerate(rows):
                own=np.asarray(owners[idx]);zz=z[j,:len(own)]
                for turn in [0,1]:
                    if np.any(own==turn):h[indices[idx],turn]+=zz[own==turn].mean(0)
        h/=np.maximum(np.linalg.norm(h,axis=2,keepdims=True),1e-12);a=h[:,0];b=h[:,1]
        representations[mode]=np.column_stack([a,b,abs(a-b),a*b])
    Path(target).parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,keys=keys,ER=np.column_stack([E,R]),S=S,**representations)
    return Path(target)
