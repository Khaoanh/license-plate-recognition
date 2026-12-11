import csv
import hashlib
import json

import pytest
from PIL import Image

import prepare_yolo_trainval as tool


def save(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def case(tmp_path, monkeypatch):
    root = tmp_path / 'source'
    root.mkdir()
    base = tmp_path / 'local'
    base.mkdir()
    monkeypatch.setattr(tool, 'BASE', base)
    rows, annotations = {}, []
    for i, split in enumerate(('train', 'val', 'test', 'quarantine')):
        path = f'{split}.png'
        # Only train/val files exist: reserved test and quarantine must not be read.
        image_path = root / path
        Image.new('RGB', (100, 50), (i * 50, 0, 0)).save(image_path)
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        row = dict(relative_path=path, group_id=f'g{i}', label=f'L{i}', sha256=digest)
        rows[split] = [row]
        if i < 2:
            annotations.append(dict(relative_path=path, sha256=digest, width='100', height='50',
                                    boxes_xyxy=json.dumps([[10, 5, 90, 45], [0, 0, 10, 10]]),
                                    location_confirmed='true', all_plates_confirmed='true', bbox_rule_confirmed='true'))
        else:
            image_path.unlink()
    paths = {k: tmp_path / f'{k}.csv' for k in rows}
    ann = tmp_path / 'annotations.csv'
    out = base / 'out'

    def run():
        for k, p in paths.items():
            save(p, tool.FIELDS, rows[k])
        save(ann, tool.ANN_FIELDS, annotations)
        return tool.prepare(root, paths['train'], paths['val'], paths['test'], paths['quarantine'], ann, out)
    return root, base, rows, annotations, out, run


def test_success_and_no_overwrite(case):
    root, base, rows, annotations, out, run = case
    run()
    with (out / 'manifest.csv').open(encoding='utf-8', newline='') as f:
        result = list(csv.DictReader(f))
    assert [r['split'] for r in result] == ['train', 'val']
    assert (out / result[0]['image']).read_bytes() == (root / 'train.png').read_bytes()
    assert (out / result[0]['label_file']).read_text().splitlines() == [
        '0 0.5000000000 0.5000000000 0.8000000000 0.8000000000',
        '0 0.0500000000 0.1000000000 0.1000000000 0.2000000000']
    assert 'test:' not in (out / 'data.yaml').read_text()
    with pytest.raises(ValueError, match='already exists'):
        run()

    assert result[0]['image'].startswith('train/images/')
    assert result[0]['label_file'].startswith('train/labels/')
    assert result[1]['image'].startswith('val/images/')
    assert result[1]['label_file'].startswith('val/labels/')
    for row in result:
        assert row['human_confirmed'] == 'true'
        assert row['label_sha256'] == hashlib.sha256((out / row['label_file']).read_bytes()).hexdigest()
        assert row['sha256'] == hashlib.sha256((out / row['image']).read_bytes()).hexdigest()
    audit = json.loads((out / 'split_audit.json').read_text(encoding='utf-8'))
    assert audit['schema'] == 'yolo-trainval-audit-v1'
    assert audit['manifest_sha256'] == hashlib.sha256((out / 'manifest.csv').read_bytes()).hexdigest()
    assert (audit['train_count'], audit['val_count']) == (1, 1)
    assert audit['input_manifest_sha256'] == {
        name: hashlib.sha256((root.parent / f'{name}.csv').read_bytes()).hexdigest()
        for name in ('train', 'val', 'test', 'quarantine', 'annotations')}
    assert 'independence not established' in audit['checker']['scope']
    assert 'test.png' not in json.dumps(audit) and 'quarantine.png' not in json.dumps(audit)
    assert not (out / 'test').exists() and not (out / 'quarantine').exists()


@pytest.mark.parametrize('box', [[0, 0, 1e-9, 1], [0, 0, 1, 1e-9]])
def test_tiny_boxes_rejected_after_rounding(case, box):
    root, base, rows, annotations, out, run = case
    annotations[0]['boxes_xyxy'] = json.dumps([box])
    with pytest.raises(ValueError, match='after YOLO rounding'):
        run()
    assert not out.exists() and not list(base.iterdir())


def test_small_box_rounds_to_positive(case):
    root, base, rows, annotations, out, run = case
    annotations[0]['boxes_xyxy'] = json.dumps([[0, 0, 6e-9, 1]])
    run()
    with (out / 'manifest.csv').open(encoding='utf-8', newline='') as f:
        row = next(csv.DictReader(f))
    assert (out / row['label_file']).read_text().split()[3] == '0.0000000001'

@pytest.mark.parametrize('field', tool.FIELDS)
@pytest.mark.parametrize('split', ['val', 'test', 'quarantine'])
def test_split_overlap_fails(case, field, split):
    root, base, rows, annotations, out, run = case
    rows[split][0][field] = rows['train'][0][field]
    with pytest.raises(ValueError):
        run()
    assert not out.exists() and not list(base.iterdir())


@pytest.mark.parametrize('field,value', [
    ('location_confirmed', 'false'), ('all_plates_confirmed', 'false'),
    ('bbox_rule_confirmed', 'false'), ('sha256', '0'*64), ('width', '99'),
    ('boxes_xyxy', '[]'), ('boxes_xyxy', '[[0,0,101,10]]'),
    ('boxes_xyxy', '[[10,0,10,1]]'), ('boxes_xyxy', '[[true,0,1,1]]'),
    ('boxes_xyxy', '[[0,0,NaN,1]]'), ('boxes_xyxy', 'not-json')])
def test_bad_annotation(case, field, value):
    root, base, rows, annotations, out, run = case
    annotations[0][field] = value
    with pytest.raises(ValueError):
        run()
    assert not out.exists() and not list(base.iterdir())


@pytest.mark.parametrize('change', ['missing', 'extra', 'duplicate', 'manifest_duplicate', 'hash', 'traversal', 'absolute'])
def test_missing_extra_duplicate_and_path(case, change):
    root, base, rows, annotations, out, run = case
    if change == 'missing': annotations.pop()
    elif change == 'extra': annotations.append(dict(annotations[0], relative_path='other.png'))
    elif change == 'duplicate': annotations.append(annotations[0].copy())
    elif change == 'manifest_duplicate': rows['train'].append(rows['train'][0].copy())
    elif change == 'hash': rows['train'][0]['sha256'] = annotations[0]['sha256'] = 'f'*64
    elif change == 'traversal': rows['train'][0]['relative_path'] = '../outside.png'
    else: rows['train'][0]['relative_path'] = '/outside.png'
    with pytest.raises(ValueError): run()
    assert not out.exists() and not list(base.iterdir())


def test_cleanup_on_build_failure(case, monkeypatch):
    root, base, rows, annotations, out, run = case
    def broken(*args):
        raise OSError('simulated publish failure')
    monkeypatch.setattr(tool, 'publish', broken)
    with pytest.raises(OSError, match='simulated'):
        run()
    assert not out.exists() and not list(base.iterdir())


def test_output_outside_base_rejected(case):
    root, base, rows, annotations, out, run = case
    with pytest.raises(ValueError, match='reports/local'):
        tool.prepare(root, 'x', 'x', 'x', 'x', 'x', base.parent / 'escape')


def test_symlink_escape(case, tmp_path):
    root, base, rows, annotations, out, run = case
    external = tmp_path / 'external.png'
    (root / 'train.png').replace(external)
    try:
        (root / 'train.png').symlink_to(external)
    except OSError:
        pytest.skip('symlink creation unavailable')
    with pytest.raises(ValueError, match='Symlink'):
        run()
    assert not out.exists()
