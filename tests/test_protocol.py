"""Data-free checks. No model, target corpus or training run is used."""
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mer_audit.evaluation.sealed import model_scores, read_sealed
from mer_audit.evaluation.stats_and_audit import audit_composite_trajectories, confusion_matrix_3c, paired_seed_student_t_ci
from mer_audit.training.protocol_io import (CORE, cell_path, digest, event_name, feature_meta,
    prepare_store, read_labels, seal, splits, store_index, write_json)


class ProtocolTests(unittest.TestCase):
    def benchmark(self, *args):
        spec = importlib.util.spec_from_file_location('release_benchmark', ROOT / 'scripts/run_benchmark.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with patch.object(sys, 'argv', ['benchmark', *map(str, args)]):
            cli.main()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta, self.truth = {}, {}
        for db, n in zip(CORE, [1, 1, 3]):
            for i in range(3*n):
                eid = f'{db}-{i}'
                self.meta[eid] = [db, 'samename']
                self.truth[eid] = i % 3
        self.plan = {'format': 1, 'protocol': 'composite', 'events': self.meta, 'models': ['symflow_3f'],
                     'seeds': [5], 'record_trajectories': False}
        write_json(self.root / 'plan.json', self.plan)

    def fill(self, bad=None):
        for fold, (_, target) in splits('composite', self.meta).items():
            cell = self.root / cell_path('symflow_3f', 5, fold)
            cell.mkdir(parents=True)
            (cell / 'checkpoint.pt').write_bytes(b'synthetic file hash fixture; never loaded')
            ids = target[::-1]
            preds = [self.truth[i] if self.meta[i][0] != 'smic_hs' else (self.truth[i]+1)%3 for i in ids]
            if bad == 'identity' and fold.startswith('casme2'):
                ids[0] = ids[1]
            np.savez(cell / 'predictions.npz', event_id=np.array(ids), logits=np.eye(3, dtype=np.float32)[preds])
        seal(self.root, self.plan, 'training')
        seal(self.root, self.plan, 'predictions')

    def test_cli_aligns_shuffled_predictions_and_truth_by_id(self):
        self.fill()
        labels = self.root / 'labels.csv'
        with labels.open('w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['event_id', 'label_3c']); writer.writerows(reversed(list(self.truth.items())))
        out = self.root / 'out'
        subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/evaluate_sealed_predictions.py'), '--run-dir', str(self.root),
                        '--labels', str(labels), '--out-dir', str(out)], check=True, capture_output=True)
        with (out / 'RESULTS.csv').open() as f:
            row = next(r for r in csv.DictReader(f) if r['scope'] == 'aggregate')
        for key in ('uar','uf1','accuracy','recall_negative','recall_positive','recall_surprise'):
            self.assertAlmostEqual(float(row[key]), 40.)

    def test_database_identity_and_macro_metrics(self):
        self.fill()
        plan, folds, preds, _ = read_sealed(self.root)
        self.assertEqual(len(folds), 3)
        plan['protocol'] = 'lodo'
        _, aggregate, _, _ = model_scores('symflow_3f', plan, folds, preds, self.truth)
        self.assertAlmostEqual(aggregate[0]['uar'], 200/3)

    def test_rejects_wrong_fold_ids_even_when_hash_matches(self):
        self.fill('identity')
        with self.assertRaisesRegex(ValueError, 'prediction IDs'):
            read_sealed(self.root)

    def test_detects_tamper_before_attempting_label_io(self):
        self.fill()
        next(self.root.rglob('checkpoint.pt')).write_bytes(b'changed')
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/evaluate_sealed_predictions.py'), '--run-dir', str(self.root),
                            '--labels', str(self.root / 'does-not-exist.csv'), '--out-dir', str(self.root/'out')], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('SHA-256 mismatch', result.stderr)
        self.assertFalse((self.root/'out').exists())

    def test_label_classes_and_degenerate_seed_stats(self):
        path = self.root/'subset.csv'
        path.write_text('event_id,label_3c\nx,1\ny,2\n')
        with self.assertRaisesRegex(ValueError, 'invalid label row'):
            read_labels(path, ['x'])
        with self.assertRaises(ValueError):
            confusion_matrix_3c([-1], [1])
        self.assertIsNone(paired_seed_student_t_ci([1.,1.,1.])[-1])
        self.assertIsNone(paired_seed_student_t_ci([2.])[1])

    def test_reject_labels_in_feature_archive(self):
        path = self.root/'features.npz'
        np.savez(path, x=[], event_id=['x'], dataset=['samm'], subject_id=['01'], representation='symflow_3f', y=[0])
        with self.assertRaisesRegex(ValueError, 'unlabeled feature archive'):
            feature_meta(path, 'symflow_3f')

    def test_external_training_reads_no_mmew_payload_and_prediction_checks_it(self):
        archive, stores, run = self.root/'source.npz', self.root/'stores', self.root/'run'
        dbs = [*CORE, 'mmew']
        np.savez(archive, x=np.zeros((4, 2, 3, 112, 112), np.float32), event_id=dbs,
                 dataset=dbs, subject_id=['s']*4, representation='symflow_3f')
        self.benchmark('prepare', '--features', 'symflow_3f='+str(archive), '--out-dir', stores)
        archive.unlink()
        store = stores/'symflow_3f'; target = store/'events'/event_name('mmew')
        target.write_bytes(b'corrupt test target; training must not inspect it')
        common = ['--features','symflow_3f='+str(store),'--out-dir',run,'--device','cpu','--sym-mask',self.root/'mask.npy']
        asymmetric_mask = np.ones((112,112), bool)
        asymmetric_mask[0, 0] = False
        np.save(self.root/'mask.npy', asymmetric_mask)
        with self.assertRaisesRegex(ValueError, 'symmetric'):
            self.benchmark('train', '--protocol','mmew','--source-labels',self.root,*common)
        self.assertFalse(run.exists())
        np.save(self.root/'mask.npy', np.ones((112,112), bool))
        with (self.root/'mmew.csv').open('w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['event_id','label_3c']); writer.writerows(zip(CORE, range(3)))
        fake = types.ModuleType('mer_audit.training.blind_trainer')
        def fit_stub(name,x,y,domains,subjects,seed,mask,device,archive_epochs,path):
            self.assertEqual(list(domains), list(CORE)); self.assertEqual(len(x), 3)
            path.write_bytes(b'fixture; no model is constructed')
        fake.train, fake.predict = fit_stub, lambda *args: self.fail('Corrupt target reached model inference.')
        read_bytes = Path.read_bytes; opened = []
        def track(p):
            if p.parent == store/'events': opened.append(p)
            return read_bytes(p)
        with patch.dict(sys.modules, {fake.__name__: fake}), patch.object(Path, 'read_bytes', track):
            self.benchmark('train', '--protocol','mmew','--seeds','2031','--source-labels',self.root,*common)
            self.assertEqual(opened, [store/'events'/event_name(e) for e in CORE])
            opened.clear()
            with self.assertRaisesRegex(ValueError, 'Feature SHA-256 mismatch: mmew'):
                self.benchmark('predict', *common)
            self.assertEqual(opened, [target])
            self.assertFalse((run/'predictions.json').exists())

    def test_retry_rebuilds_all_predictions_from_sealed_checkpoints(self):
        model = 'symflow_3f'
        events = list(self.meta)
        archive, store = self.root/'synthetic.npz', self.root/'store'
        np.savez(archive, x=np.zeros((len(events), 2, 3, 112, 112), np.float32),
                 event_id=events, dataset=[self.meta[e][0] for e in events],
                 subject_id=[self.meta[e][1] for e in events], representation=model)
        prepare_store(archive, model, store)
        mask = self.root/'mask.npy'
        np.save(mask, np.ones((112, 112), dtype=bool))
        run = self.root/'original'
        run.mkdir()
        _, store_hash = store_index(store, model)
        plan = dict(self.plan, feature_index_sha256={model: store_hash}, mask_sha256=digest(mask))
        write_json(run/'plan.json', plan)
        keys = list(splits('composite', self.meta))
        for key in keys:
            cell = run / cell_path(model, 5, key)
            cell.mkdir(parents=True)
            (cell/'checkpoint.pt').write_bytes(b'synthetic checkpoint')
        seal(run, plan, 'training')
        original_seal = digest(run/'training.json')
        calls = []
        def predict(name, seed, x, sym, device, path, with_epochs):
            calls.append(path.parent.name)
            if len(calls) == 2:
                raise RuntimeError('injected interruption')
            return np.zeros((len(x), 3), np.float32), None
        fake = types.ModuleType('mer_audit.training.blind_trainer')
        fake.train, fake.predict = lambda *a: self.fail('Retry trained a model.'), predict
        args = ['predict', '--features', model+'='+str(store), '--out-dir', run, '--sym-mask', mask, '--device', 'cpu']
        with patch.dict(sys.modules, {fake.__name__: fake}):
            with self.assertRaisesRegex(RuntimeError, 'injected interruption'):
                self.benchmark(*args)
            self.assertEqual(calls, keys[:2])
            self.assertFalse((run/'predictions.json').exists())
            partial = run / cell_path(model, 5, keys[0]) / 'predictions.npz'
            partial_hash = digest(partial)
            with self.assertRaisesRegex(ValueError, 'retry-to'):
                self.benchmark(*args)
            for tag in ('regular', 'truncated'):
                restart = self.root / tag
                if tag == 'truncated':
                    (run/'predictions.json').write_text('{"plan_sha', encoding='utf-8')
                self.benchmark(*args, '--retry-to', restart)
                self.assertEqual(calls[-len(keys):], keys)
                recovered, _, preds, _ = read_sealed(restart)
                self.assertEqual(recovered, plan)
                self.assertEqual(len(preds), len(keys))
            self.assertEqual(digest(run/'training.json'), original_seal)
            self.assertEqual(digest(partial), partial_hash)
            self.assertEqual(len(list(run.rglob('predictions.npz'))), 1)
            # An existing complete manifest cannot be used to generate another batch.
            completed_args = [restart if value == run else value for value in args]
            with self.assertRaisesRegex(ValueError, 'already has a prediction manifest'):
                self.benchmark(*completed_args, '--retry-to', self.root/'unused')

    def test_per_subject_peak_ties_and_missing_classes(self):
        # On subject a both epochs get one event right. They get different classes right.
        labels = {'a': np.array([0, 1]), 'b': np.array([2])}
        onehot = np.eye(3, dtype=np.float32)
        trajectories = {'a': onehot[[[0, 0], [1, 1]]], 'b': onehot[[[2], [2]]]}
        kwargs = dict(subject_epoch_logits=trajectories,
                      subject_blind_logits={s: arr[-1] for s, arr in trajectories.items()},
                      subject_labels=labels, subject_db={'a':'casme2', 'b':'samm'}, bootstrap_draws=8)
        result = audit_composite_trajectories(**kwargs)
        self.assertEqual(result['per_subject_peak']['recalls'], [100., 0., 100.])
        self.assertEqual(result['perfect_100pct_peak_folds'], 1)
        self.assertIsNone(result['per_database']['casme2']['peak_uar'])
        with self.assertRaisesRegex(ValueError, 'Missing reference class in pooled'):
            audit_composite_trajectories(**{**kwargs, 'subject_labels': {'a': labels['a']}})

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional PyTorch runtime not installed')
    def test_prediction_initializes_backend_before_loading_a_checkpoint(self):
        from mer_audit.training import blind_trainer as trainer
        torch = trainer.torch
        for backend, name, start_value in (
                (torch.backends.cudnn, 'deterministic', False), (torch.backends.cudnn, 'benchmark', True),
                (torch.backends.cudnn, 'allow_tf32', True), (torch.backends.cuda.matmul, 'allow_tf32', True)):
            self.addCleanup(setattr, backend, name, getattr(backend, name))
            setattr(backend, name, start_value)
        def check_then_stop(*args, **kwargs):
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertFalse(torch.backends.cudnn.benchmark)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            raise RuntimeError('stop before loading a model')
        with patch.object(torch, 'load', side_effect=check_then_stop):
            with self.assertRaisesRegex(RuntimeError, 'stop before loading a model'):
                trainer.predict('symflow_3f', 5, None, None, 'cpu', self.root/'unused', False)


if __name__ == '__main__':
    unittest.main()

