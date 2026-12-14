import sys
from pathlib import Path
from unittest import TestCase
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/p) for p in ['src','scripts']]
import numpy as np
import pandas as pd
from v7 import OUT,REF,BLOCKS,scale_blocks,inputs,pair_bootstrap


class FusionChecks(TestCase):
    def test_balance(self):
        np.testing.assert_array_equal(np.sort(np.concatenate(list(BLOCKS.values()))),np.arange(1612))
        for ix in BLOCKS.values():
            self.assertAlmostEqual((scale_blocks(1)[ix]**2).sum(),.25)

    def test_outputs(self):
        for mode in ['grouped5','lopo']:
            d,splits,_=inputs(mode)
            folder=OUT/mode
            r=pd.read_csv(folder/'oof.csv',dtype={'group_id':str})
            f=np.full(len(d),-1)
            for fold,tr,va in splits:
                self.assertFalse(set(d.iloc[tr].group_id)&set(d.iloc[va].group_id))
                f[va]=fold
            self.assertEqual(len(r),464*9)
            self.assertTrue(r.score.between(0,1).all())
            np.testing.assert_array_equal(r.correct_credit,(r.score>.5)==r.y)
            np.testing.assert_allclose(r.brier,(r.y-r.score)**2,atol=1e-14)
            t=pd.read_csv(folder/'summary.csv',index_col=0)
            for name,g in r.groupby('model'):
                for col in ['pair_id','group_id','y']:
                    np.testing.assert_array_equal(g[col],d[col])
                np.testing.assert_array_equal(g.fold,f)
                self.assertAlmostEqual(g.correct_credit.mean(),t.loc[name,'accuracy'])
                self.assertAlmostEqual(g.brier.mean(),t.loc[name,'brier'])
            pred=r.pivot(index='pair_id',columns='model',values='score')
            np.testing.assert_allclose(pred.Mean,(pred[REF]+pred.P52)/2)
            for row in pd.read_csv(folder/'ci.csv').itertuples():
                expected=pair_bootstrap(r,row.model,row.reference)
                for col in ['delta_pair_accuracy','CI_low','CI_high']:
                    self.assertAlmostEqual(getattr(row,col),expected[col])
