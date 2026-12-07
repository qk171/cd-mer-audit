#!/usr/bin/env python3
"""Build a label-free feature archive from supplied landmarks and original frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mer_audit.preprocessing.alignment_and_flow import (
    binary_mask, build_keyframe_flow_code, build_t9_flow_codes, create_tvl1_solver,
    estimate_onset_similarity_warp, project_face_hull, sample_uniform_t9_indices,
    warp_event_frames,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True, help='Unlabeled event manifest (see docs/DATA_PREPARATION.md).')
    p.add_argument('--frames-root', type=Path, required=True)
    p.add_argument('--mode', choices=('symflow_3f', 'refflow_9f', 'stepflow_9f'), required=True)
    p.add_argument('--common-mask', type=Path, default=ROOT / 'masks/common_support_224.npy')
    p.add_argument('--sym-mask', type=Path, default=ROOT / 'masks/SYM112.npy')
    p.add_argument('--output', type=Path, required=True, help='New .npz archive; existing files are never overwritten.')
    p.add_argument('--profile-cpu', action='store_true', help='Record wall time for frame decoding, warping and flow. Excludes landmark detection.')
    return p.parse_args()


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate key in JSON manifest.')
    return result


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f'Expected a nonempty string without surrounding whitespace for {name}.')
    return value


def load_manifest(path):
    entries = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_object)
    if not isinstance(entries, list) or not entries:
        raise ValueError('Expected a nonempty JSON array of unlabeled events.')
    required = {'event_id', 'dataset', 'subject_id', 'clip_relpath', 'onset', 'offset', 'frames', 'onset_landmarks_5pt'}
    allowed = required | {'apex', 'face_polygon_xy', 'face_hull_224'}
    seen = set()
    for i, ev in enumerate(entries):
        if not isinstance(ev, dict) or not required <= ev.keys() or ev.keys() - allowed:
            raise ValueError(f'Invalid fields in manifest entry {i}; do not include labels. See docs/DATA_PREPARATION.md.')
        eid = _text(ev['event_id'], 'event_id')
        if eid in seen:
            raise ValueError(f'Duplicate event_id: {eid}')
        seen.add(eid)
        for key in ('dataset', 'subject_id', 'clip_relpath'):
            _text(ev[key], key)
        if ('face_polygon_xy' in ev) == ('face_hull_224' in ev):
            raise ValueError(f'{eid}: supply exactly one of face_polygon_xy or face_hull_224.')
        if type(ev['onset']) is not int or type(ev['offset']) is not int or ev['onset'] >= ev['offset']:
            raise ValueError(f'{eid}: expected integer onset < offset.')
        if not isinstance(ev['frames'], dict):
            raise ValueError(f'{eid}: frames must be an index-to-filename object.')
    return entries


def _child(root, path):
    part = Path(_text(path, 'relative path'))
    if part.is_absolute() or part.drive or '..' in part.parts:
        raise ValueError(f'Not a relative path: {part}')
    target = (root / part).resolve(strict=True)
    if not target.is_relative_to(root):
        raise ValueError(f'Path is outside the supplied root: {part}')
    return target


def _gray(path):
    # imdecode handles filenames with arbitrary Unicode, including on Windows.
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if img is None:
        raise ValueError(f'Could not decode grayscale image: {path}')
    return img


def extract_event(ev, root, mode, common, sym, solver):
    o, z = ev['onset'], ev['offset']
    frames = {int(k): v for k, v in ev['frames'].items()}
    if len(frames) != len(ev['frames']) or o not in frames or z not in frames:
        raise ValueError('Duplicate numeric frame index or missing interval endpoint.')
    clip = _child(root, ev['clip_relpath'])
    if mode == 'symflow_3f':
        apex = ev.get('apex')
        if type(apex) is not int or apex not in frames or not o <= apex <= z:
            raise ValueError('SymFlow-3F needs a supplied in-range apex; no apex is inferred.')
        indices = [o, apex, z]
    else:
        indices = sample_uniform_t9_indices(o, z, sorted(frames))
    matrix = estimate_onset_similarity_warp(ev['onset_landmarks_5pt'])
    hull = (project_face_hull(ev['face_polygon_xy'], matrix) if 'face_polygon_xy' in ev
            else binary_mask(ev['face_hull_224'], (224, 224), 'face_hull_224'))
    ids = list(dict.fromkeys(indices))
    decoded = [_gray(_child(clip, frames[k])) for k in ids]
    warped, valid = warp_event_frames(decoded, matrix)
    lookup = dict(zip(ids, warped))
    ordered = np.stack([lookup[k] for k in indices])
    if mode == 'symflow_3f':
        return build_keyframe_flow_code(ordered, valid, hull, common, sym, solver, frame_ids=indices)
    return build_t9_flow_codes(ordered, valid, hull, common, sym, mode='ref' if mode == 'refflow_9f' else 'step',
                               flow_solver=solver, frame_ids=indices)


def main():
    args = parse_args()
    if args.output.suffix.lower() != '.npz' or args.output.exists():
        raise ValueError('Choose an unused .npz output path.')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root = args.frames_root.resolve(strict=True)
    common = binary_mask(np.load(args.common_mask, allow_pickle=False), (224, 224), 'common_support_224')
    sym = binary_mask(np.load(args.sym_mask, allow_pickle=False), (112, 112), 'SYM112')
    events = load_manifest(args.manifest)
    solver = create_tvl1_solver()
    meta = {k: np.asarray([ev[k] for ev in events], dtype=np.str_) for k in ('event_id', 'dataset', 'subject_id')}
    meta['representation'] = np.asarray(args.mode, dtype=np.str_)
    times = []
    n_phase = 2 if args.mode == 'symflow_3f' else 8
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Stage the uncompressed tensor on disk to avoid multiple full-corpus RAM copies.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        path = Path(temporary) / 'x.npy'
        x = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(events), n_phase, 3, 112, 112))
        try:
            for i, ev in enumerate(events):
                start = time.perf_counter()
                try:
                    code = extract_event(ev, root, args.mode, common, sym, solver)
                except (ValueError, TypeError, KeyError, RuntimeError, OSError, cv2.error) as exc:
                    raise ValueError(f"{ev['event_id']}: {exc}") from exc
                times.append(1000 * (time.perf_counter() - start))
                x[i] = code
            if args.profile_cpu:
                meta['cpu_ms'] = np.asarray(times, dtype=np.float64)
            # Exclusive creation prevents a concurrent invocation from replacing an archive.
            with args.output.open('xb') as out:
                try:
                    np.savez_compressed(out, x=x, **meta)
                except BaseException:
                    out.close()
                    args.output.unlink(missing_ok=True)
                    raise
        finally:
            del x  # release the mapped file before removing the temporary directory on Windows
    print(f'Saved {len(events)} unlabeled {args.mode} events to {args.output}.')
    if args.profile_cpu:
        print(f'Extraction wall time: median {np.median(times):.2f} ms/event (excludes landmark detection).')


if __name__ == '__main__':
    main()
