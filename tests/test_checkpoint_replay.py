"""Synthetic checks only; no real subjects, checkpoints or labels are needed."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

P = Path(__file__).resolve().parents[1] / 'scripts' / 'replay_checkpoint_audit.py'
S = importlib.util.spec_from_file_location('audit_replay',P); R=importlib.util.module_from_spec(S); S.loader.exec_module(R)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.root=Path(t.name)
        self.cohort=self.root/'cohort.csv'; self.truth=self.root/'truth.csv'; self.manifest=self.root/'inventory.json'
        self.a=['a1','a2','a3','a4']; self.b=['b1','b2','b3']; ids=self.a+self.b
        self.cohort.write_text('event_id,dataset,subject_id\n'+''.join(f'{e},{e[0]},s1\n' for e in reversed(ids)))
        y=[0,0,1,2,0,1,2]; self.truth.write_text('event_id,label_3c\n'+''.join(f'{e},{v}\n' for e,v in zip(ids,y)))
        self.m={'version':1,'cohort':self.ref(self.cohort),'models':{'example':{'seeds':[7],'epochs':2}},'folds':[]}
        eye=np.eye(3,dtype=np.float32)
        a=self.root/'a.npz'; bl=[1,1,2,0]; ep=[[0,0,0,0],[1,1,1,2]]
        np.savez(a,opaque_ids=self.a[::-1],epoch_logits=eye[ep][:,::-1],blind_window_logits=eye[bl][::-1],unaveraged_final_logits=eye[ep[-1]][::-1]);
        self.m['folds'].append({'model':'example','seed':7,'dataset':'a','subject_id':'s1','archive':self.ref(a)})
        b=self.root/'blind.npz'; h=self.root/'trajectory.npz'
        np.savez(b,event_id=self.b[::-1],logits=eye[[1,2,0]][::-1]); np.savez(h,event_id=self.b,logits=eye[[[0,1,2],[0,1,2]]]);
        self.m['folds'].append({'model':'example','seed':7,'dataset':'b','subject_id':'s1','blind':self.ref(b),'trajectory':self.ref(h)})
        self.save()

    def ref(self,p): return {'path':p.name,'sha256':R.sha(p.read_bytes())}
    def save(self): self.manifest.write_text(json.dumps(self.m))

    def test_end_to_end_ties_reordered_rows_and_same_subject_across_dbs(self):
        out=self.root/'scores'; receipt=R.replay(self.manifest,self.truth,out,'custom',R.sha(self.manifest.read_bytes()))
        with (out/'summary.csv').open() as f: rows=list(csv.DictReader(f))
        u=next(r for r in rows if r['metric']=='UAR')
        self.assertAlmostEqual(float(u['peak_mean']),200/3); self.assertAlmostEqual(float(u['final_mean']),700/9)
        self.assertEqual(float(u['blind_mean']),0.); self.assertAlmostEqual(float(u['gap_subject95_high_pp']),200/3)
        self.assertEqual(u['gap_seed95_low_pp'],''); self.assertEqual(float(u['perfect_folds_mean']),1.); self.assertEqual(receipt['n_subjects'],2)
        self.assertEqual(receipt['bootstrap_draws'],10000); self.assertTrue(receipt['independently_pinned_manifest'])
        with (out/'per_database.csv').open() as f: dbrows=list(csv.DictReader(f))
        self.assertAlmostEqual(float(next(r for r in dbrows if r['dataset']=='a' and r['metric']=='UAR')['peak_mean']),100/3)
        with (out/'by_budget.csv').open() as f: brows=list(csv.DictReader(f))
        b1=next(r for r in brows if int(r['candidate_k'])==1 and r['metric']=='UAR')
        b2=next(r for r in brows if int(r['candidate_k'])==2 and r['metric']=='UAR')
        self.assertAlmostEqual(float(b1['peak_mean']),700/9); self.assertAlmostEqual(float(b1['gap_vs_final_mean_pp']),0.)
        self.assertAlmostEqual(float(b2['peak_mean']),200/3); self.assertAlmostEqual(float(b2['gap_vs_blind_mean_pp']),200/3)
        self.assertIn('by_budget.csv',receipt['output_sha256'])
        self.assertEqual(R.budget_indices(60,10).tolist(),[5,11,17,23,29,35,41,47,53,59])
        self.assertEqual(R.budget_indices(200,1).tolist(),[199])

    def test_tamper_and_missing_inventory_rejected_before_opening_truth(self):
        (self.root/'a.npz').write_bytes(b'changed'); missing=self.root/'absent.csv'
        with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'): R.replay(self.manifest,missing,self.root/'unused','custom')
        self.m['folds'].pop(0); self.save()
        with self.assertRaisesRegex(ValueError,'Incomplete'): R.replay(self.manifest,missing,self.root/'unused','custom')
        with self.assertRaisesRegex(ValueError,'seven'): R.replay(self.manifest,missing,self.root/'unused','paper')

    def test_early_archive_rejects_wrong_ids_epoch_order_and_invalid_final(self):
        ep=np.zeros((2,4,3),np.float32); blind=np.zeros((4,3),np.float32); p=self.root/'early.npz'
        np.savez(p,ids=self.a,epochs=[1,2],epoch_logits=ep,fixed_logits=blind); bl, x=R.archive(p.read_bytes(),self.a,2)
        self.assertEqual(x.shape,(2,4)); self.assertEqual(bl.tolist(),[0]*4)
        np.savez(p,ids=self.a,epochs=[2,1],epoch_logits=ep,fixed_logits=blind)
        with self.assertRaisesRegex(ValueError,'chronological'): R.archive(p.read_bytes(),self.a,2)
        np.savez(p,ids=self.a[:3]+self.a[:1],epoch_logits=ep,fixed_logits=blind)
        with self.assertRaisesRegex(ValueError,'event ID'): R.archive(p.read_bytes(),self.a,2)
        bad=blind.copy(); bad[:,1]=1
        np.savez(p,opaque_ids=self.a,epoch_logits=ep,blind_window_logits=blind,unaveraged_final_logits=bad)
        with self.assertRaisesRegex(ValueError,'final logits'): R.archive(p.read_bytes(),self.a,2)

    def test_bootstrap_matches_literal_stratified_draws_and_paired_t(self):
        subjects=[('a','1'),('a','2'),('b','1'),('b','2'),('b','3')]; rng=np.random.Generator(np.random.PCG64(77))
        cubes=rng.integers(0,7,(5,3,3,3,3)); draws=131
        fast,valid=R.subject_ci(R.draw_weights(subjects,draws),cubes)
        gen=np.random.Generator(np.random.PCG64(2025)); values=[]
        for _ in range(draws):
            i=gen.integers(0,2,2).tolist()+(2+gen.integers(0,3,3)).tolist(); metric=R.measures(cubes[i].sum(0)); values.append(metric[:,2,:].mean(0)-metric[:,0,:].mean(0))
        self.assertEqual(valid,draws); np.testing.assert_allclose(fast,np.percentile(values,[2.5,97.5],axis=0).T)
        lo,hi=R.seed_ci(np.array([1.,2.,3.])); self.assertAlmostEqual(lo,2.-4.3026527299/np.sqrt(3)); self.assertAlmostEqual(lo+hi,4.)
        # All bootstrap draws lack at least one ground-truth class.
        cubes[:]=0; result,count=R.subject_ci(R.draw_weights(subjects,3),cubes); self.assertEqual(result,[[None,None],[None,None]]); self.assertEqual(count,0)


class Figure2ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = P.with_name('reproduce_paper_figures.py')
        spec = importlib.util.spec_from_file_location('repro_figs', script)
        cls.plotter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.plotter)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.summary, self.budget = [], []
        for model, epochs in R.PAPER_EPOCHS.items():
            seeds = [2031] if model == 'mroi_pyr_l' else [2031, 2032, 2033]
            for metric in ('uar', 'uf1'):
                self.summary.append(dict(model=model, metric=metric, n_folds=68, n_seeds=len(seeds),
                                         blind_mean=67.0, final_mean=67.0, peak_mean=77.0))
                for k in R.model_budgets(epochs):
                    self.budget.append(dict(model=model, metric=metric, candidate_k=k, total_epochs=epochs,
                                            seeds=';'.join(map(str, seeds)), gap_vs_final_mean_pp=0.0 if k == 1 else 10.0))

    def write_replay(self, summary, budget, **receipt_fields):
        receipt = dict(profile='paper', n_events=442, n_subjects=68, n_model_seed_folds=1292, output_sha256={})
        receipt.update(receipt_fields)
        for filename, rows in [('summary.csv', summary), ('by_budget.csv', budget)]:
            path = self.root / filename
            with path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            receipt['output_sha256'][filename] = R.sha(path.read_bytes())
        (self.root / 'receipt.json').write_text(json.dumps(receipt), encoding='utf-8')

    def plot(self):
        self.plotter.fig2(self.root, self.root, replay_dir=self.root)

    def test_complete_paper_replay_with_current_and_legacy_names(self):
        self.write_replay(self.summary, self.budget)
        self.plot()
        output = self.root / 'fig2_oracle_peak_vec.pdf'
        original = output.read_bytes()
        self.assertTrue(original.startswith(b'%PDF'))
        for row in self.summary + self.budget:
            row['model'] = R.PAPER_DISPLAY[row['model']]
            row['metric'] = row['metric'].upper()
        self.write_replay(self.summary, self.budget)
        self.plot()
        self.assertEqual(original, output.read_bytes())

    def test_reject_custom_cohort_missing_receipt_and_modified_csvs(self):
        for overrides, error in [
            ({'profile': 'custom', 'n_subjects': 2}, '--profile paper'),
            ({'n_events': 7}, '442 events'),
            ({'n_subjects': 2}, '68 subjects'),
            ({'n_model_seed_folds': 14}, '1292 model/seed folds'),
        ]:
            with self.subTest(overrides=overrides):
                self.write_replay(self.summary, self.budget, **overrides)
                with self.assertRaisesRegex(ValueError, error):
                    self.plot()
        (self.root / 'receipt.json').unlink()
        with self.assertRaisesRegex(ValueError, 'receipt.json'):
            self.plot()
        for filename in ('by_budget.csv', 'summary.csv'):
            with self.subTest(filename=filename):
                self.write_replay(self.summary, self.budget)
                with (self.root / filename).open('ab') as f:
                    f.write(b'\n')
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    self.plot()
        self.assertFalse((self.root / 'fig2_oracle_peak_vec.pdf').exists())

    def test_reject_incomplete_duplicate_and_mismatched_schedule_even_with_valid_hashes(self):
        for summary, budget, error in [
            (self.summary[1:], self.budget, 'summary.csv'),
            (self.summary + self.summary[:1], self.budget, 'summary.csv'),
            ([dict(self.summary[0], n_folds=2)] + self.summary[1:], self.budget, 'summary.csv'),
            ([dict(self.summary[0], n_seeds=3)] + self.summary[1:], self.budget, 'summary.csv'),
            (self.summary, self.budget[:-1], 'by_budget.csv'),
            (self.summary, self.budget + [dict(self.budget[0], model='MROI-Pyr-L')], 'by_budget.csv'),
            (self.summary, [dict(self.budget[0], seeds='2099')] + self.budget[1:], 'by_budget.csv'),
            (self.summary, [dict(self.budget[0], total_epochs=3)] + self.budget[1:], 'by_budget.csv'),
        ]:
            with self.subTest(table=error, first=budget[0], counts=(len(summary), len(budget))):
                self.write_replay(summary, budget)
                with self.assertRaisesRegex(ValueError, error):
                    self.plot()
        self.assertFalse((self.root / 'fig2_oracle_peak_vec.pdf').exists())


if __name__=='__main__': unittest.main()

