"""Independently audit saved predictions against the frozen page/fold manifest."""
import pandas as pd
import numpy as np
from compare_overlap import inputs, ROOT, settings, pair_bootstrap


def verify(mode):
    pairs, splits, _ = inputs(mode)
    folder = ROOT/'outputs/overlap_v1'/mode
    names = ['P52','P50','ER24','ER24_JOINT']
    if mode=='grouped5':
        names += ['Polite38','Prompt12','Toxic2']
    cfg = settings()
    folds = np.full(len(pairs),-1)
    for f,tr,va in splits:
        assert (folds[va]==-1).all()
        folds[va]=f
        assert set(pairs.iloc[tr].page_id).isdisjoint(pairs.iloc[va].page_id)
    assert (folds>=0).all()
    frames = []
    for name in names:
        t = pd.read_csv(folder/(name+'.csv'),dtype={'pair_id':str,'group_id':str})
        assert t.model.eq(name).all() and t.pair_id.is_unique
        pd.testing.assert_frame_equal(t[['pair_id','group_id','y']],pairs[['pair_id','group_id','y']])
        np.testing.assert_array_equal(t.fold,folds)
        assert t.pred.isin([0,1]).all() and t.C.isin(cfg['C']).all()
        assert t.percentile.isin(cfg['percentiles']).all()
        assert t.groupby('fold')[['C','percentile']].nunique().eq(1).all().all()
        np.testing.assert_array_equal(t.correct_credit,t.pred.eq(t.y).astype(int))
        frames.append(t)
    rows = pd.concat(frames)
    pd.testing.assert_frame_equal(pd.read_csv(folder/'summary.csv',index_col=0),
                                  rows.groupby('model').correct_credit.agg(['sum','size','mean']))
    expected = pd.DataFrame([pair_bootstrap(rows,m,r) for m in ['ER24','ER24_JOINT'] for r in ['P52','P50']])
    pd.testing.assert_frame_equal(expected,pd.read_csv(folder/'comparison.csv'))
    print(mode, len(splits), len(rows),'predictions OK')


if __name__=='__main__':
    verify('grouped5')
    verify('lopo')
