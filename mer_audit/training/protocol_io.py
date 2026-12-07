"""Label-free metadata, deterministic split keys and manifest integrity checks."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np

CORE = ('casme2', 'samm', 'smic_hs')
MODELS = {'symflow_3f': 2, 'refflow_9f': 8}
PROTOCOLS = ('lodo', 'mmew', 'composite')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        print(file=f)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def new_dir(path):
    path.mkdir(parents=True, exist_ok=False)


def strings(arr):
    check(arr.ndim == 1 and arr.dtype.kind == 'U', 'Expected a Unicode ID vector.')
    values = arr.tolist()
    check(bool(values) and all(s and s == s.strip() for s in values), 'Empty or padded identifiers.')
    return values


def model_paths(specs):
    paths = {}
    for pair in specs:
        name, sep, value = pair.partition('=')
        check(sep and name in MODELS and name not in paths and value, 'Expected unique supported MODEL=PATH pairs.')
        paths[name] = Path(value)
    return paths


def feature_meta(path, model):
    with np.load(path, allow_pickle=False) as z:
        required = {'x', 'event_id', 'dataset', 'subject_id', 'representation'}
        check(required <= set(z.files) <= required | {'cpu_ms'}, 'Expected an unlabeled feature archive with known keys only.')
        m = z['representation']
        check(m.shape == () and m.dtype.kind == 'U' and m.item() == model, 'Representation mismatch.')
        ids, dbs, subs = (strings(z[k]) for k in ('event_id', 'dataset', 'subject_id'))
    check(len(set(ids)) == len(ids) == len(dbs) == len(subs), 'Duplicate IDs or inconsistent metadata lengths.')
    check(set(dbs) <= set((*CORE, 'mmew')), 'Unsupported corpus identifier.')
    return {eid: [db, sub] for eid, db, sub in zip(ids, dbs, subs)}


def feature_data(path, model, n):
    with np.load(path, allow_pickle=False) as z:
        x = z['x']
    check(x.dtype == np.float32 and x.shape == (n, MODELS[model], 3, 112, 112), 'Incorrect feature shape or dtype.')
    for row in x:
        check(np.isfinite(row).all(), 'Non-finite features.')
    return x


def event_name(event):
    return hashlib.sha256(event.encode('utf-8')).hexdigest() + '.npy'


def prepare_store(archive, model, root):
    """Independent, label-free preparation step. Only this step opens the archive."""
    meta = feature_meta(archive, model)
    x = feature_data(archive, model, len(meta))
    new_dir(root / 'events')
    hashes = {}
    for eid, value in zip(meta, x, strict=True):
        path = root / 'events' / event_name(eid)
        with path.open('xb') as f:
            np.save(f, value, allow_pickle=False)
        hashes[eid] = digest(path)
    write_json(root / 'index.json', {'format': 1, 'representation': model, 'events': meta, 'event_sha256': hashes})


def store_index(root, model):
    """Return only identities and frozen metadata; never stat or open any event file."""
    raw = (root / 'index.json').read_bytes()
    index = json.loads(raw)
    check(index.get('format') == 1 and index.get('representation') == model and set(index) == {'format', 'representation', 'events', 'event_sha256'}, 'Invalid prepared feature index.')
    meta, hashes = index['events'], index['event_sha256']
    check(isinstance(meta, dict) and meta and isinstance(hashes, dict) and meta.keys() == hashes.keys(), 'Invalid prepared feature inventory.')
    for e, row in meta.items():
        check(isinstance(e, str) and e and e == e.strip() and isinstance(row, list) and len(row) == 2 and row[0] in (*CORE, 'mmew') and isinstance(row[1], str) and row[1] and row[1] == row[1].strip(), 'Invalid prepared event identity.')
        check(isinstance(hashes[e], str) and len(hashes[e]) == 64 and all(c in '0123456789abcdef' for c in hashes[e]), 'Invalid event digest metadata.')
    return index, hashlib.sha256(raw).hexdigest()


def read_events(root, index, ids):
    """Read, hash and decode only the caller's authorized event subset."""
    size = (MODELS[index['representation']], 3, 112, 112)
    x = np.empty((len(ids), *size), dtype=np.float32)
    for i, eid in enumerate(ids):
        content = (root / 'events' / event_name(eid)).read_bytes()
        check(hashlib.sha256(content).hexdigest() == index['event_sha256'][eid], 'Feature SHA-256 mismatch: ' + eid)
        row = np.load(io.BytesIO(content), allow_pickle=False)
        check(row.shape == size and row.dtype == np.float32 and np.isfinite(row).all(), 'Invalid event features.')
        x[i] = row
    return x


def splits(protocol, meta):
    check(protocol in PROTOCOLS, 'Unknown protocol.')
    by_db = {d: [i for i, (db, _) in meta.items() if db == d] for d in (*CORE, 'mmew')}
    check(all(by_db[d] for d in CORE), 'Each core corpus must be present.')
    core = [i for i, (d, _) in meta.items() if d in CORE]
    if protocol == 'mmew':
        check(by_db['mmew'], 'MMEW is missing.')
        return {'mmew': (core, by_db['mmew'])}
    if protocol == 'lodo':
        targets = {db: by_db[db] for db in CORE}
    else:
        targets = {}
        for eid in core:
            db, sub = meta[eid]
            key = db + '__' + sub.encode('utf-8').hex()
            targets.setdefault(key, []).append(eid)
    result = {}
    for key, test in sorted(targets.items()):
        held = set(test)
        result[key] = ([i for i in core if i not in held], test)
        check(result[key][0] and test, 'Empty split.')
    return result


def read_labels(path, expected):
    values = {}
    allowed = set(expected)
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == ['event_id', 'label_3c'], 'Expected exactly event_id,label_3c columns.')
        for row in reader:
            eid = row['event_id']
            check(None not in row and eid in allowed and eid not in values and row['label_3c'] in ('0', '1', '2'), 'Unknown, duplicate, or invalid label row.')
            values[eid] = int(row['label_3c'])
    check(values.keys() == allowed, 'Label IDs must exactly match the specified cohort.')
    return values


def cells(plan):
    return [(model, seed, fold) for model in plan['models'] for seed in plan['seeds']
            for fold in splits(plan['protocol'], plan['events'])]


def cell_path(model, seed, fold):
    return f'{model}/seed_{seed}/{fold}'


def expected_files(plan, stage):
    files = []
    for model, seed, fold in cells(plan):
        cell = cell_path(model, seed, fold)
        if stage == 'training':
            files.append(cell + '/checkpoint.pt')
        else:
            files.append(cell + '/predictions.npz')
            if plan['record_trajectories']:
                files.append(cell + '/trajectory.npz')
    return files


def load_plan(root):
    plan = read_json(root / 'plan.json')
    check(plan.get('format') == 1 and plan.get('protocol') in PROTOCOLS, 'Unsupported run plan.')
    models, seeds = plan['models'], plan['seeds']
    check(isinstance(models, list) and models and len(set(models)) == len(models) and set(models) <= MODELS.keys(), 'Invalid model list.')
    check(isinstance(seeds, list) and seeds and len(set(seeds)) == len(seeds) and all(type(s) is int and 0 <= s < 2**32 for s in seeds), 'Invalid seeds.')
    check(type(plan['record_trajectories']) is bool and (not plan['record_trajectories'] or plan['protocol'] == 'composite'), 'Invalid trajectory mode.')
    events = plan['events']
    check(isinstance(events, dict) and all(isinstance(e, str) and e and isinstance(v, list) and len(v) == 2 and v[0] in (*CORE, 'mmew') and isinstance(v[1], str) and v[1] for e, v in events.items()), 'Invalid cohort metadata.')
    splits(plan['protocol'], events)
    return plan


def seal(root, plan, stage):
    files = expected_files(plan, stage)
    data = {'plan_sha256': digest(root / 'plan.json'), 'files': {p: digest(root / p) for p in files}}
    if stage == 'predictions':
        data['training_manifest_sha256'] = digest(root / 'training.json')
    write_json(root / (stage + '.json'), data)


def verify(root, plan, stage):
    manifest = read_json(root / (stage + '.json'))
    check(manifest['plan_sha256'] == digest(root / 'plan.json'), 'Run plan hash mismatch.')
    if stage == 'predictions':
        check(manifest.get('training_manifest_sha256') == digest(root / 'training.json'), 'Training manifest hash mismatch.')
    files = manifest['files']
    check(set(files) == set(expected_files(plan, stage)), 'Incomplete or foreign manifest inventory.')
    for name, expected in files.items():
        check(digest(root / name) == expected, 'SHA-256 mismatch: ' + name)


def copy_training_for_prediction(root, destination, plan):
    """Copy the frozen inputs of an interrupted prediction to an unused run directory."""
    check(not destination.resolve().is_relative_to(root.resolve()),
          'Choose a new retry directory outside the original run.')
    new_dir(destination)
    for name in ['plan.json', *expected_files(plan, 'training'), 'training.json']:
        output = destination / name
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, output)
    verify(destination, plan, 'training')


def checked_logits(path, expected, trajectory=False):
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == {'event_id', 'logits'}, 'Unexpected prediction keys.')
        ids = strings(z['event_id'])
        check(len(ids) == len(set(ids)) and set(ids) == set(expected), 'Duplicate, omitted, or wrong-fold prediction IDs.')
        values = z['logits']
    shape = (60, len(ids), 3) if trajectory else (len(ids), 3)
    check(values.shape == shape and values.dtype == np.float32 and np.isfinite(values).all(), 'Invalid logits.')
    positions = {eid: i for i, eid in enumerate(ids)}
    return values.take([positions[i] for i in expected], axis=-2)

