"""Exercise the documented extraction CLI on artificial moving texture, never a face."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class ExtractionTests(unittest.TestCase):
    def test_short_interval_and_missing_apex(self):
        rng = np.random.default_rng(47)
        base = rng.integers(0, 256, (224, 224), dtype=np.uint8)
        mask = np.load(ROOT / 'masks/SYM112.npy', allow_pickle=False)
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            clip = directory / 'clip'
            clip.mkdir()
            for i in range(3):
                ok, encoded = cv2.imencode('.png', np.roll(base, i, axis=1))
                self.assertTrue(ok)
                (clip / f'{i}.png').write_bytes(encoded.tobytes())
            event = dict(event_id='artificial-event', dataset='casme2', subject_id='artificial-subject',
                         onset=0, offset=2, clip_relpath='clip', frames={str(i): f'{i}.png' for i in range(3)},
                         onset_landmarks_5pt=[[52,68],[172,68],[112,121],[71,172],[153,172]],
                         face_polygon_xy=[[20,50],[112,15],[204,50],[197,173],[112,210],[27,173]])
            manifest = directory / 'events.json'
            manifest.write_text(json.dumps([event]), encoding='utf-8')
            def extract(mode):
                out = directory / (mode + '.npz')
                return subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/extract_features.py'),
                                       '--manifest', str(manifest), '--frames-root', str(directory),
                                       '--mode', mode, '--output', str(out)], capture_output=True, text=True), out
            ref, out = extract('refflow_9f')
            self.assertEqual(ref.returncode, 0, ref.stderr)
            with np.load(out, allow_pickle=False) as z:
                self.assertEqual(set(z.files), {'x', 'event_id', 'subject_id', 'dataset', 'representation'})
                fields = z['x'][0]
                self.assertEqual(fields.shape, (8,3,112,112))
                self.assertFalse(np.any(fields[0]))  # First rounded time point equals the onset.
                self.assertFalse(np.any(fields[..., ~mask]))
                self.assertTrue(np.any(fields[1]))
            bad, rejected = extract('symflow_3f')
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn('apex', bad.stderr)
            self.assertFalse(rejected.exists())
            event['apex'] = 1
            manifest.write_text(json.dumps([event]), encoding='utf-8')
            good, out = extract('symflow_3f')
            self.assertEqual(good.returncode, 0, good.stderr)
            with np.load(out, allow_pickle=False) as z:
                np.testing.assert_array_equal(fields[1], z['x'][0,0])
