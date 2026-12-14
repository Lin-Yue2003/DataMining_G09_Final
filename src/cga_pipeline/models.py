from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from joblib import Memory
from pathlib import Path
from .features import Text,Cached,DialogueProxy
from .common import protocol

def build_model(model_id,root):
    spec=protocol(root)['models'][model_id]
    if spec['family']!='lr':raise ValueError('Neural models use neural.py, not GridSearchCV.')
    word=Pipeline([('text',Text()),('tfidf',TfidfVectorizer(ngram_range=(1,2),max_features=12000,min_df=2,sublinear_tf=True)),('identity','passthrough')],memory=Memory(Path(root)/'cache/tfidf_training_only',verbose=0))
    cgrid={'classifier__C':spec['C']}
    if spec.get('layers'):
        layer=Cached('ER')
        if spec.get('proxy'):layer=FeatureUnion([('ER',layer),('proxy',DialogueProxy(spec['proxy']))])
        branches=[('word',word),('layers',Pipeline([('features',layer),('scale',StandardScaler())]))]
        if spec.get('semantic'):branches.append(('semantic',Cached(spec['semantic'])))
        representation=FeatureUnion(branches)
        cgrid['representation__transformer_weights']=[{'word':1.,'layers':w,**({'semantic':s} if spec.get('semantic') else {})} for w in spec['layer_weights'] for s in spec.get('semantic_weights',[None])]
    else:representation=word
    model=Pipeline([('representation',representation),('classifier',LogisticRegression(solver='liblinear',max_iter=3000,random_state=42))])
    return model,cgrid

