import ast
import csv
import hashlib
import json
from pathlib import Path
import sys
import types

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks' / 'yolo_finetune_trial.ipynb'


def source(cell):
    return ''.join(cell['source'])


@pytest.fixture
def cells():
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    assert nb['nbformat'] == 4
    return nb['cells']


def test_syntax(cells):
    for cell in cells:
        if cell['cell_type'] == 'code':
            assert cell['outputs'] == [] and cell['execution_count'] is None
            ast.parse('\n'.join(s for s in source(cell).splitlines() if not s.lstrip().startswith(('%', '!'))))
    assert '%pip install ultralytics==8.4.230' in ''.join(map(source, cells))


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def env(cells, monkeypatch, tmp_path):
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: 'stub'), __version__='stub')
    monkeypatch.setitem(sys.modules, 'torch', torch)
    ns = {}
    exec(next(source(c) for c in cells if 'def preflight()' in source(c)), ns)
    monkeypatch.setattr(ns['importlib'].metadata, 'version', lambda _: '8.4.230')
    monkeypatch.setattr(ns['shutil'], 'disk_usage', lambda _: (100, 50, 50))
    root = tmp_path / 'dataset'
    rows = []
    for split in ('train', 'val'):
        for kind in ('images', 'labels'):
            (root / split / kind).mkdir(parents=True)
        image = f'{split}/images/{split}.jpg'
        label = f'{split}/labels/{split}.txt'
        (root / image).write_bytes(split.encode())
        (root / label).write_text('0 0.5 0.5 0.5 0.5\n', encoding='utf-8')
        rows.append(dict(split=split, relative_path=f'original/{split}.jpg', group_id=split,
                         label=split, sha256=digest((root / image).read_bytes()), width='10', height='10',
                         image=image, label_file=label, label_sha256=digest((root / label).read_bytes()), human_confirmed='true'))
    def save():
        with (root / 'manifest.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=ns['FIELDS'])
            writer.writeheader()
            writer.writerows(rows)
        audit = dict(schema='yolo-trainval-audit-v1', manifest_sha256=digest((root / 'manifest.csv').read_bytes()),
                     checker={'name': 'prepare_yolo_trainval', 'version': 1, 'checks': ['relative_path', 'group_id', 'label', 'sha256'], 'scope': 'technical metadata disjointness only; test independence not established'},
                     train_count=1, val_count=1, input_manifest_sha256={k: 'a'*64 for k in ('train', 'val', 'test', 'quarantine', 'annotations')})
        (root / 'split_audit.json').write_text(json.dumps(audit), encoding='utf-8')
        (root / 'data.yaml').write_text('path: .\ntrain: train/images\nval: val/images\nnames:\n  0: license_plate\n', encoding='utf-8')
    save()
    old = tmp_path / 'old' / 'best.pt'
    old.parent.mkdir()
    old.write_bytes(b'original')
    ns.update(DATASET_ROOT=root, OLD_WEIGHTS=old, BACKUP_DIR=tmp_path/'backup', CANDIDATE_ROOT=tmp_path/'candidate', EXPECTED_SHA256=digest(b'original'))
    return ns, rows, save


def test_fail_closed_and_gpu(env):
    ns, _, _ = env
    with pytest.raises(RuntimeError, match='Chưa duyệt'):
        ns['preflight']()
    ns['APPROVED'] = True
    ns['torch'].cuda.is_available = lambda: False
    with pytest.raises(RuntimeError, match='GPU'):
        ns['preflight']()


def test_valid_and_protected_paths(env, tmp_path):
    ns, _, _ = env
    ns['APPROVED'] = True
    ns['preflight']()
    old = ns['OLD_WEIGHTS']
    for path in (ns['DATASET_ROOT']/'train', ns['DATASET_ROOT'], tmp_path, old.parent, ns['BACKUP_DIR']/'x'):
        ns['CANDIDATE_ROOT'] = path
        with pytest.raises(RuntimeError, match='Output'):
            ns['new_run']('baseline')
    assert old.read_bytes() == b'original'


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'image', 'label', 'label_path', 'group', 'plate', 'image_hash', 'unconfirmed', 'audit', 'bbox', 'test', 'symlink'])
def test_reject_bad_dataset(env, mutation):
    ns, rows, save = env
    root = ns['DATASET_ROOT']
    if mutation == 'missing':
        (root/rows[0]['image']).unlink()
    elif mutation == 'extra':
        (root/'train/images/extra.jpg').write_bytes(b'extra')
    elif mutation == 'image':
        (root/rows[0]['image']).write_bytes(b'corrupt')
    elif mutation == 'label':
        (root/rows[0]['label_file']).write_text('corrupt')
    elif mutation == 'label_path':
        rows[0]['label_file'] = '../outside.txt'; save()
    elif mutation == 'group':
        rows[1]['group_id'] = rows[0]['group_id']; save()
    elif mutation == 'plate':
        rows[1]['label'] = rows[0]['label']; save()
    elif mutation == 'image_hash':
        (root/rows[1]['image']).write_bytes((root/rows[0]['image']).read_bytes())
        rows[1]['sha256'] = rows[0]['sha256']; save()
    elif mutation == 'unconfirmed':
        rows[0]['human_confirmed'] = 'false'; save()
    elif mutation == 'audit':
        (root/'manifest.csv').write_text('corrupt')
    elif mutation == 'bbox':
        p = root/rows[0]['label_file']; p.write_text('0 nan 0.5 1 1')
        rows[0]['label_sha256'] = digest(p.read_bytes()); save()
    elif mutation == 'test':
        rows[0]['image'] = 'test/images/a.jpg'; save()
    elif mutation == 'symlink':
        try:
            (root/'train/images/link').symlink_to(root/rows[0]['image'])
        except OSError:
            pytest.skip('symlink unavailable')
    with pytest.raises((ValueError, OSError)):
        ns['verify_dataset']()


def test_training_lifecycle(env, cells, monkeypatch):
    ns, _, _ = env
    ns['APPROVED'] = True
    baseline = next(source(c) for c in cells if "train_run('baseline', 1)" in source(c))
    full = next(source(c) for c in cells if "train_run('full', FULL_EPOCHS)" in source(c))
    ns['CONTINUE_FULL_TRAINING'] = True
    with pytest.raises(RuntimeError, match='baseline'):
        exec(full, ns)
    calls = []
    class Model:
        def __init__(self, path, task):
            calls.append((path, task))
        def train(self, **kwargs):
            raise RuntimeError('training failed')
    monkeypatch.setitem(sys.modules, 'ultralytics', types.SimpleNamespace(YOLO=Model))
    with pytest.raises(RuntimeError, match='training failed'):
        exec(baseline, ns)
    assert not ns['BASELINE_COMPLETED']
    runs = list(ns['CANDIDATE_ROOT'].iterdir())
    assert len(runs) == 1 and (runs[0]/'INCOMPLETE').is_file()
    with pytest.raises(RuntimeError, match='baseline'):
        exec(full, ns)
    def success(self, **kwargs):
        path = Path(kwargs['project'])/'train'/'weights'
        path.mkdir(parents=True)
        (path/'best.pt').write_bytes(b'checkpoint')
    Model.train = success
    exec(baseline, ns)
    assert ns['BASELINE_COMPLETED']
    completed = ns['run']
    assert not (completed/'INCOMPLETE').exists()
    old_contents = (completed/'train/weights/best.pt').read_bytes()
    exec(full, ns)
    assert ns['run'] != completed and not (ns['run']/'INCOMPLETE').exists()
    assert (completed/'train/weights/best.pt').read_bytes() == old_contents
    assert all(path == str(ns['OLD_WEIGHTS'].resolve()) and task == 'detect' for path, task in calls)
    assert ns['OLD_WEIGHTS'].read_bytes() == b'original'


def test_setup_failure_cleans_run(env, monkeypatch):
    ns, _, _ = env
    ns['APPROVED'] = True
    def fail(*args, **kwargs):
        raise OSError('setup failed')
    monkeypatch.setattr(ns['json'], 'dump', fail)
    with pytest.raises(OSError, match='setup failed'):
        ns['new_run']('baseline')
    assert list(ns['CANDIDATE_ROOT'].iterdir()) == []


def test_missing_checkpoint_and_cache_cleanup(env, cells, monkeypatch):
    ns, _, _ = env
    ns['APPROVED'] = True
    baseline = next(source(c) for c in cells if "train_run('baseline', 1)" in source(c))
    class Model:
        def __init__(self, *args, **kwargs):
            pass
        def train(self, **kwargs):
            (ns['DATASET_ROOT']/'train'/'labels.cache').write_bytes(b'cache')
    monkeypatch.setitem(sys.modules, 'ultralytics', types.SimpleNamespace(YOLO=Model))
    with pytest.raises(RuntimeError, match='checkpoint'):
        exec(baseline, ns)
    assert not ns['BASELINE_COMPLETED']
    assert not (ns['DATASET_ROOT']/'train'/'labels.cache').exists()
    assert next(ns['CANDIDATE_ROOT'].iterdir()).joinpath('INCOMPLETE').exists()


@pytest.mark.parametrize('edge,valid', [('0.1666666666', True), ('0.1666666664', False)])
def test_bbox_rounding_tolerance(env, edge, valid):
    ns, rows, save = env
    p = ns['DATASET_ROOT'] / rows[0]['label_file']
    p.write_text(f'0 {edge} 0.5 0.3333333333 0.5\n', encoding='utf-8')
    rows[0]['label_sha256'] = digest(p.read_bytes())
    save()
    if valid:
        ns['verify_dataset']()
    else:
        with pytest.raises(ValueError, match='BBox'):
            ns['verify_dataset']()


def test_converter_end_to_end(env, tmp_path, monkeypatch):
    import prepare_yolo_trainval as converter
    from PIL import Image

    ns, _, _ = env
    source_root = tmp_path / 'source'
    source_root.mkdir()
    monkeypatch.setattr(converter, 'BASE', tmp_path)
    paths = {}
    annotations = []
    for index, split in enumerate(('train', 'val', 'test', 'quarantine')):
        image = source_root / f'{split}.png'
        Image.new('RGB', (3, 3), (index * 30, 0, 0)).save(image)
        sha = digest(image.read_bytes())
        paths[split] = tmp_path / f'{split}.csv'
        with paths[split].open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=converter.FIELDS)
            writer.writeheader()
            writer.writerow(dict(relative_path=image.name, group_id=split, label=split, sha256=sha))
        if split in ('train', 'val'):
            annotations.append(dict(relative_path=image.name, sha256=sha, width=3, height=3,
                                    boxes_xyxy='[[0, 0, 1, 1]]', location_confirmed='true',
                                    all_plates_confirmed='true', bbox_rule_confirmed='true'))
    annotation_path = tmp_path / 'annotations.csv'
    with annotation_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=converter.ANN_FIELDS)
        writer.writeheader()
        writer.writerows(annotations)
    output = tmp_path / 'converted'
    converter.prepare(source_root, paths['train'], paths['val'], paths['test'], paths['quarantine'], annotation_path, output)
    ns['DATASET_ROOT'] = output
    ns['verify_dataset']()
    (output / 'data.yaml').write_text('path: .\ntest: test/images\n', encoding='utf-8')
    with pytest.raises(ValueError, match='data.yaml'):
        ns['verify_dataset']()
