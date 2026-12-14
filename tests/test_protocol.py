import sys,json,tempfile,importlib.util
from pathlib import Path
from unittest import TestCase,main,skipUnless,mock
import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cga_pipeline.common import ROOT,protocol,read_json,write_json,digest
from cga_pipeline.data import development,inner_folds,TEXT_COLUMNS
from cga_pipeline.features import activate_banks,Cached,DialogueProxy,dialogue_proxies
from cga_pipeline.metrics import metric_row,paired_bootstrap
from cga_pipeline.cv import start_run,select_champion
from cga_pipeline.final_test import evaluate_final,freeze_run,consume_once
from cga_pipeline.custodian import materialize

class ProtocolTests(TestCase):
    @classmethod
    def setUpClass(cls):cls.dev,cls.folds=development(ROOT);activate_banks([ROOT/'cache/development_bank.npz'])
    def test_frozen_split_and_inner_isolation(self):
        self.assertEqual(len(self.dev),1016)
        for f,tr,va in self.folds:
            train=self.dev.iloc[tr].reset_index(drop=True)
            for a,b in inner_folds(train,142+f):
                for key in ['group_id','page_id','pair_id','prefix_hash']:self.assertTrue(set(train.iloc[a][key]).isdisjoint(train.iloc[b][key]))
    def test_rank_budget_tie_and_AP(self):
        r=metric_row([1,0,1,0,0],[.9,.9,.1,.1,0],['b','a','c','d','e'])
        self.assertEqual(r['reviewed'],1);self.assertEqual(r['TP'],0);self.assertAlmostEqual(r['AP'],.5)
        for n,k in [(202,41),(204,41),(254,51)]:
            y=np.arange(n)%2;s=np.linspace(0,1,n);self.assertEqual(metric_row(y,s,[str(i) for i in range(n)])['reviewed'],k)
    def test_feature_allowlist_and_dimensions(self):
        a=self.dev.iloc[:8].copy();b=a.copy();b['y']=1-b.y;b['group_id']='changed';b['future_text']='not a feature'
        for name,width in [('ER',24),('S',768),('Ind',1536),('Joint',1536)]:
            x=Cached(name).transform(a);self.assertEqual(x.shape,(8,width));np.testing.assert_array_equal(x,Cached(name).transform(b))
        for name,width in [('request',16),('role',16),('all',32)]:
            x=DialogueProxy(name).transform(a);self.assertEqual(x.shape,(8,width));self.assertTrue(np.isfinite(x).all());np.testing.assert_array_equal(x,DialogueProxy(name).transform(b))
    def test_bootstrap_identical_scores(self):
        d=pd.DataFrame({'group_id':['a','a','b','b'],'conversation_id':['1','2','3','4'],'y':[1,0,1,0],'fold':[0]*4,'a':[.8,.7,.2,.1],'b':[.8,.7,.2,.1]})
        ci=paired_bootstrap(d,'a','b',B=100)
        self.assertEqual(ci['AP_CI_low'],0);self.assertEqual(ci['R20_CI_high'],0)
    def test_new_run_required_after_code_change(self):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);(r/'configs').mkdir();(r/'cache').mkdir();(r/'src').mkdir();(r/'model_sources').mkdir();(r/'cache/development_bank.npz').write_bytes(b'fixture')
            write_json(r/'configs/protocol.json',{'protocol_id':'synthetic','data':{'sha256':{}}})
            f=r/'src/fixture.py';f.write_text('x=1');start_run(r,'trial');f.write_text('x=2')
            with self.assertRaises(ValueError):start_run(r,'trial')
            with self.assertRaises(ValueError):start_run(r,'../unsafe_id')
    def test_all_disabled_gates_do_no_IO(self):
        with mock.patch('cga_pipeline.final_test.read_examples',side_effect=AssertionError('must not open')),mock.patch('cga_pipeline.final_test.authorize',side_effect=AssertionError('must not authorize')),mock.patch('cga_pipeline.final_test.select_champion',side_effect=AssertionError('must not select')):
            self.assertIn('SKIPPED',evaluate_final(holdout_path='/does/not/exist',enabled=False));self.assertIn('SKIPPED',freeze_run(enabled=False))
        self.assertIn('SKIPPED',materialize('/does/not/exist','/does/not/exist',enabled=False))
    def test_locked_release_stops_before_holdout_read(self):
        with tempfile.TemporaryDirectory() as t:
            release=Path(t)/'release.json';write_json(release,{'status':'LOCKED','approved_by':'','approved_at':''})
            with mock.patch('cga_pipeline.final_test.read_examples',side_effect=AssertionError('must not read')):
                with self.assertRaises(PermissionError):evaluate_final(root=ROOT,frozen_dir=t,release_path=release,holdout_path='NEVER_OPEN',confirmation=protocol(ROOT)['final_test']['confirmation_phrase'],enabled=True)
    def test_one_shot_guard(self):
        with tempfile.TemporaryDirectory() as t:
            consume_once(t,'synthetic')
            with self.assertRaises(FileExistsError):consume_once(t,'synthetic')
    def test_split_bank_restores_exact_original_and_rejects_corruption(self):
        import runpy,shutil
        assemble=runpy.run_path(str(ROOT/'scripts/assemble_cache.py'))['ensure_bank']
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'cache').mkdir()
            for i in range(2):
                name='development_bank.npz.part%02d'%i
                shutil.copyfile(ROOT/'cache'/name,root/'cache'/name)
            bank=assemble(root)
            self.assertEqual(digest(bank),read_json(ROOT/'cache/development_bank.meta.json')['sha256'])
            self.assertEqual(assemble(root),bank)
            bank.write_bytes(b'corrupt local cache')
            with self.assertRaises(ValueError):assemble(root)
            self.assertEqual(bank.read_bytes(),b'corrupt local cache')
    def test_synthetic_final_end_to_end_and_repeated_read_block(self):
        # Synthetic fixture only: actual 254 holdout examples are never loaded.
        d=pd.DataFrame({'conversation_id':['synthetic-'+str(i) for i in range(4)],'group_id':['g0','g0','g1','g1'],'text1':['x']*4,'text2':['y']*4,'y':[0,1,0,1]})
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t);model=DummyClassifier(strategy='prior').fit(np.zeros((4,1)),d.y);joblib.dump(model,folder/'fixture.joblib')
            synthetic_path=folder/'synthetic_holdout.jsonl';d.to_json(synthetic_path,orient='records',lines=True)
            frozen={'fingerprint':'synthetic-fp','panel':['B0_Word','B2_SER'],'champion':'B2_SER','models':{n:{'kind':'lr','artifact':'fixture.joblib'} for n in ['B0_Word','B2_SER']},'artifacts':{'fixture.joblib':digest(folder/'fixture.joblib')}}
            write_json(folder/'freeze.json',frozen);release=folder/'release.json';write_json(release,{'status':'RELEASED','approved_by':'SYNTHETIC_UNIT_TEST','approved_at':'not a real release','freeze_sha256':digest(folder/'freeze.json')})
            def fake_bank(frame,target,root):np.savez_compressed(target,keys=np.array([],dtype=str),ER=np.zeros((0,24)));return target
            with mock.patch('cga_pipeline.final_test.fingerprint',return_value='synthetic-fp'),mock.patch('cga_pipeline.final_test.read_examples',return_value=d.copy()) as loader,mock.patch('cga_pipeline.final_test.validate_holdout',side_effect=lambda frame,root:frame),mock.patch('cga_pipeline.extractors.extract_bank',side_effect=fake_bank):
                result=evaluate_final(ROOT,folder,release,synthetic_path,protocol(ROOT)['final_test']['confirmation_phrase'],True)
                self.assertEqual(set(result.n),{4});self.assertEqual(read_json(folder/'FINAL_TEST_CONSUMED.json')['state'],'COMPLETED')
                with self.assertRaises(FileExistsError):evaluate_final(ROOT,folder,release,synthetic_path,protocol(ROOT)['final_test']['confirmation_phrase'],True)
                self.assertEqual(loader.call_count,1)
    def test_selection_guardrails_and_complete_seeds(self):
        p=protocol(ROOT);names=p['campaign']['required_models']+[f'{n}__seed{s}' for n in ['N0_JointFrozen','N1_JointFT'] for s in p['neural']['seeds']]
        s=pd.DataFrame({'model':names,'AP_mean':.642,'recall_at_20pct_mean':.2775,'TP':141,'complete_1016':True,'completed_folds':5}).set_index('model')
        s.loc['C3_DialogueAll',['AP_mean','recall_at_20pct_mean','TP']]=[.68,.26,130]
        with mock.patch('cga_pipeline.cv.summarize',return_value=s),mock.patch('cga_pipeline.cv.write_json'):
            self.assertEqual(select_champion()['champion'],'B2_SER')
            s.loc['C3_DialogueAll',['recall_at_20pct_mean','TP']]=[.28,143];self.assertEqual(select_champion()['champion'],'C3_DialogueAll')
            with mock.patch('cga_pipeline.cv.summarize',return_value=s.drop('N1_JointFT__seed44')):
                with self.assertRaises(ValueError):select_champion()

@skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),'Optional neural dependencies not installed')
class NeuralSmokeTests(TestCase):
    def test_joint_forward_gradient_and_epoch_tie(self):
        import torch
        from transformers import BertConfig
        from cga_pipeline.neural import JointModel,collate,choose_epoch,deterministic
        torch.set_num_threads(2);deterministic(42)
        model=JointModel(config=BertConfig(vocab_size=256,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,max_position_embeddings=32),train_encoder=True);model.eval()
        batch=collate([([101,110,102,111,102],[-1,0,-1,1,-1],[0,0,0,1,1])])
        logits=model(batch);self.assertEqual(tuple(logits.shape),(1,));logits.sum().backward()
        self.assertTrue(any(x.grad is not None and x.grad.abs().sum()>0 for x in model.encoder.parameters()))
        epoch,means=choose_epoch([[{'inner_AP':.5},{'inner_AP':.7},{'inner_AP':.7}]]*3);self.assertEqual(epoch,2)
    def test_accumulation_matches_effective_batch_with_short_tail(self):
        import torch
        from transformers import BertConfig
        from cga_pipeline import neural
        real_class=neural.JointModel
        config=BertConfig(vocab_size=256,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,max_position_embeddings=32)
        def tiny(folder,train_encoder,dropout):return real_class(config=config,train_encoder=train_encoder,dropout=dropout)
        cfg=dict(protocol(ROOT)['neural']);cfg['head_dropout']=0.
        frozen=torch.tensor(np.random.default_rng(1).normal(size=(17,64)),dtype=torch.float32)
        tokens=[([101,110,102,111,102],[-1,0,-1,1,-1],[0,0,0,1,1])]*17;y=np.arange(17)%2
        with mock.patch('cga_pipeline.neural.JointModel',side_effect=tiny):
            cfg['micro_batch_size']=8;a,_=neural.fit(None,tokens,y,np.arange(17),42,False,1,cfg,'cpu',frozen=frozen)
            cfg['micro_batch_size']=16;b,_=neural.fit(None,tokens,y,np.arange(17),42,False,1,cfg,'cpu',frozen=frozen)
        for pa,pb in zip(a.head.parameters(),b.head.parameters()):torch.testing.assert_close(pa,pb,atol=2e-6,rtol=2e-6)

if __name__=='__main__':main()
