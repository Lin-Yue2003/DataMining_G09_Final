from pathlib import Path
import sys
from unittest import TestCase
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.feature_selection import SelectPercentile
from sklearn.preprocessing import StandardScaler
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'scripts')]
from compare_overlap import inputs, settings, worker, grid_scores


class CheckOverlap(TestCase):
    def test_dense_solver(self):
        rng=np.random.default_rng(71)
        cfg=settings()
        for n in [2,24,52,1560]:
            x=rng.normal(size=(90,n))
            y=np.arange(90)%2
            scores=grid_scores(x[:60],x[60:],y[:60],y[60:],cfg['C'],cfg)
            np.testing.assert_array_equal(scores,[
                LogisticRegression(C=c,solver='liblinear',random_state=42,max_iter=3000)
                .fit(x[:60],y[:60]).score(x[60:],y[60:]) for c in cfg['C']])

    def test_official_grid(self):
        pairs,splits,X=inputs('grouped5')
        cfg=settings()
        y=pairs.y.to_numpy()
        _,tr,va=splits[0]
        for key in ['P52','ER24']:
            model=Pipeline([('scaler',StandardScaler()),('featselect',SelectPercentile()),
                            ('logreg',LogisticRegression(solver='liblinear',random_state=42,max_iter=3000))])
            ref=GridSearchCV(model,{'logreg__C':cfg['C'],'featselect__percentile':cfg['percentiles']},cv=3,error_score='raise')
            ref.fit(X[key][tr],y[tr])
            pred,c,p=worker(X[key],y,tr,va,cfg)
            self.assertEqual(ref.best_params_,{'logreg__C':c,'featselect__percentile':p})
            np.testing.assert_array_equal(pred,ref.predict(X[key][va]))

    def test_population(self):
        pairs,splits,X=inputs('lopo')
        self.assertEqual(len(splits),425)
        self.assertEqual(sorted(np.concatenate([va for _,_,va in splits])),list(range(464)))
        self.assertEqual(pairs.y.sum(),232)
        self.assertEqual(X['ER24_JOINT'].shape,(464,1560))
        self.assertEqual(X['P52'].shape,(464,52))
        self.assertTrue(np.all(np.isin(X['Polite38'],[-1,0,1])))
        np.testing.assert_array_equal(X['P52'][:,[25,51]],X['Toxic2'])
