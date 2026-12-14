import re
import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin
from .data import pair_key

WORD=re.compile(r"[a-z]+(?:'[a-z]+)?")
_BANK={}
def activate_banks(paths):
    global _BANK
    bank={}
    for path in paths:
        with np.load(path,allow_pickle=False) as d:
            for name in d.files:
                if name=='keys':continue
                target=bank.setdefault(name,{})
                for key,value in zip(d['keys'],d[name]):
                    if key in target:np.testing.assert_allclose(target[key],value,atol=1e-7)
                    target[str(key)]=value
    _BANK=bank

class Text(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None):return self
    def transform(self,X):return (X.text1+' TURNBREAK '+X.text2).to_numpy()

class Cached(BaseEstimator,TransformerMixin):
    def __init__(self,kind='ER'):self.kind=kind
    def fit(self,X,y=None):return self
    def transform(self,X):
        if self.kind not in _BANK:raise RuntimeError('Activate the frozen feature bank before training/prediction.')
        try:return np.array([_BANK[self.kind][pair_key(a,b)] for a,b in zip(X.text1,X.text2)])
        except KeyError as e:raise RuntimeError('Missing label-free features. Extract into a separate bank first; never refit on validation/test labels.') from e

REQUEST_NAMES=['t1_question','t1_request','t1_reflective','t2_acknowledge','t2_reason','t2_action','t2_referral','t2_refusal','t2_disengage','lexical_overlap','question_referral','request_reason','request_refusal','reflection_referral','reflection_action','acknowledge_refusal']
ROLE_NAMES=[f'{name}_t{turn}' for turn in [1,2] for name in ['moderation','past_marker','attack_mention','you_rate','quote_report','moderation_attack','past_attack','sanction']]
RULES={
 'request':r'\b(?:could you|would you|can you|please|why|how|explain|clarify|provide|source|reference|summary|summarize|summarise)\b',
 'reflective':r'\b(?:summary|summarize|summarise|consensus|rfc|what you learned|what you have learned)\b',
 'acknowledge':r'\b(?:thanks|thank you|appreciate|sorry|i agree)\b',
 'reason':r'\b(?:because|since|due to|reason|evidence|source|reference|policy)\b',
 'action':r"\b(?:i'll|i will|let's|we can|i can|propose|suggest)\b",
 'referral':r'\b(?:read my|read the|see my|see the|talk page|wiki_link|rfc|ani)\b',
 'refusal':r"\b(?:won't|will not|no intention|refuse|not my responsibility|not my style)\b",
 'disengage':r"\b(?:end of discussion|goodbye|stop discussing|won't discuss|will not discuss)\b",
 'moderation':r'\b(?:warn|warning|warnings|block|blocked|ban|banned|administrator|policy|tolerated)\b',
 'past':r'\b(?:previous|previously|earlier|recent|again|already|history|have been|you have|because of)\b',
 'attack':r'\b(?:attack|attacks|attacking|harass|harassment|personal insult)\b',
 'quote':r'\b(?:said|wrote|called|quoted|quotation)\b|["“”]',
 'sanction':r'\b(?:i have blocked|this account|your account|one week|for \d+ days)\b'
}
def matches(name,text):return float(bool(re.search(RULES[name],text.lower())))
def dialogue_proxies(a,b):
    q=float('?' in a);request=matches('request',a);reflect=matches('reflective',a)
    ack,reason,action,referral,refusal,disengage=[matches(k,b) for k in ['acknowledge','reason','action','referral','refusal','disengage']]
    sa=set(WORD.findall(a.lower()));sb=set(WORD.findall(b.lower()));overlap=len(sa&sb)/max(1,len(sa|sb))
    request_values=[q,request,reflect,ack,reason,action,referral,refusal,disengage,overlap,q*referral,request*reason,request*refusal,reflect*referral,reflect*action,ack*refusal]
    role=[]
    for text in [a,b]:
        mod=matches('moderation',text);past=matches('past',text);attack=matches('attack',text);words=WORD.findall(text.lower())
        role += [mod,past,attack,sum(x in ['you','your','yours'] for x in words)/max(1,len(words)),matches('quote',text),mod*attack,past*attack,matches('sanction',text)]
    return np.array(request_values),np.array(role)

class DialogueProxy(BaseEstimator,TransformerMixin):
    """Lexical proxies only. No claim of validated intention/role/temporal inference."""
    def __init__(self,group='all'):self.group=group
    def fit(self,X,y=None):return self
    def transform(self,X):
        rows=[]
        for a,b in zip(X.text1,X.text2):
            request,role=dialogue_proxies(a,b)
            rows.append(request if self.group=='request' else role if self.group=='role' else np.r_[request,role])
        return np.array(rows)

