import io
import json
import zipfile

import cv2
import numpy as np
import pytest
import evaluate_multiplate as ev


def row():
    return dict(review_image='x.jpg', source_image='LP_detection/images/val/x.jpg', source_labels='LP_detection/labels/val/x.txt', width='20', height='10', box_count='2', labeled_boxes_xyxy='[[0,0,10,10],[10,0,20,10]]', review_location_confirmed='true', review_uncertain='false', review_missing_boxes='', review_status='CONFIRMED', review_ocr_statuses_json='["confirmed","unreadable"]', review_plate_texts_json='["AB12","secret"]')


def test_matching_max_cardinality_and_ties(monkeypatch):
    scores = [[.9, .8], [.7, .1]]
    monkeypatch.setattr(ev, 'iou', lambda a, b: scores[a][b])
    assert ev.match_boxes([0, 1], [0, 1]) == [(0, 1), (1, 0)]
    monkeypatch.setattr(ev, 'iou', lambda a, b: .7)
    assert ev.match_boxes([0, 1], [0, 1]) == ev.match_boxes([0, 1], [0, 1])
    assert ev.match_boxes([], [0]) == []
    assert ev.match_boxes([0], []) == []


@pytest.mark.parametrize('key,value', [('review_location_confirmed','false'), ('review_uncertain','true'), ('review_missing_boxes','missing'), ('review_status','UNCONFIRMED'), ('width','21'), ('labeled_boxes_xyxy','[[0,0,100,10]]')])
def test_gating(key, value):
    r = row(); trusted = r.copy(); r[key] = value
    with pytest.raises(ValueError): ev.validate_row(r, trusted)


def test_paths_and_ocr():
    r = row(); trusted = r.copy(); assert len(ev.validate_row(r, trusted)) == 2
    assert ev.ocr_labels(r, 2) == (['AB12', None], True)
    r['review_ocr_statuses_json'] = 'bad'
    assert ev.ocr_labels(r, 2) == ([None, None], False)
    with pytest.raises(ValueError): ev.safe_source('LP_detection/images/../secret', 'images')


def test_suspicion_and_ocr_metrics():
    gt = [[0,0,10,10],[10,0,20,10]]
    assert ev.suspicious([0,0,15,10], [0,1], gt)
    assert not ev.suspicious([0,0,14,10], [0,1], gt)
    assert not ev.suspicious([0,0,20,10], [0], gt)
    m = ev.branch_metrics(gt, ['AB12','CD34'], [{'bbox':gt[0], 'crop':None}], lambda _: ('AB12', 4))
    assert (m['tp'], m['fp'], m['fn'], m['ocr_exact'], m['ocr_matched']) == (1,0,1,1,1)
    assert m['e2e_edits'] == 4


def test_run_no_inference_for_unconfirmed_and_splits(tmp_path):
    r = row(); bad = dict(r, review_image='bad.jpg', review_location_confirmed='false'); trusted = [r.copy(), bad.copy()]
    ok, image = cv2.imencode('.jpg', np.zeros((10,20,3), dtype=np.uint8)); assert ok
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as z: z.writestr(r['source_image'], image.tobytes())
    calls = []
    def detector(im):
        calls.append(1)
        return [{'bbox':(0,0,10,10), 'crop':im}, {'bbox':(10,0,20,10), 'crop':im}]
    def merge(boxes): return [((0,0,20,10), [0,1])]
    buffer.seek(0)
    with zipfile.ZipFile(buffer) as z:
        report = ev.run([r,bad], trusted, z, detector, lambda _: ('AB12',4), merge, tmp_path, True)
    assert len(calls) == 1
    assert report['counts']['valid_location'] == 1
    assert report['counts']['suspicious_groups'] == 1
    assert report['counts']['suspicious_images'] == 1
    assert report['branches']['original']['tp'] == 2
    assert report['branches']['merge']['tp'] == 1
    assert report['branches']['original']['matched_exact'] == 1
    assert len(list(tmp_path.glob('*.jpg'))) == 1


def test_location_does_not_require_ocr_columns():
    reviewed = row()
    trusted = reviewed.copy()
    del reviewed['review_ocr_statuses_json']
    del reviewed['review_plate_texts_json']
    assert len(ev.validate_row(reviewed, trusted)) == 2
    assert ev.ocr_labels(reviewed, 2) == ([None, None], False)


def test_cli_without_confirmed_images_does_not_load_model_or_report(tmp_path, monkeypatch, capsys):
    import csv
    reviewed = row()
    reviewed['review_location_confirmed'] = 'false'
    trusted_path, input_path = tmp_path / 'trusted.csv', tmp_path / 'input.csv'
    for path in (trusted_path, input_path):
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=reviewed.keys()); writer.writeheader(); writer.writerow(reviewed)
    monkeypatch.setattr(ev, 'REVIEW', trusted_path)
    monkeypatch.setattr(ev, 'load_models', lambda: pytest.fail('model must not be loaded'))
    monkeypatch.setattr(ev, 'ROOT', tmp_path)
    out = tmp_path / 'reports' / 'local' / 'out'
    ev.main([str(input_path), '--zip', str(tmp_path / 'missing.zip'), '--out', str(out), '--ocr'])
    assert not out.exists()
    assert 'không chạy model' in capsys.readouterr().out


def test_cli_no_metrics_when_confirmed_source_is_missing(tmp_path, monkeypatch, capsys):
    import csv
    reviewed = row()
    trusted_path, input_path = tmp_path / 'trusted.csv', tmp_path / 'input.csv'
    for path in (trusted_path, input_path):
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=reviewed.keys()); writer.writeheader(); writer.writerow(reviewed)
    archive = tmp_path / 'empty.zip'
    with zipfile.ZipFile(archive, 'w'):
        pass
    merge = tmp_path / 'merge.py'
    merge.write_text('def merged_boxes(boxes): return []\n', encoding='utf-8')
    monkeypatch.setattr(ev, 'REVIEW', trusted_path)
    monkeypatch.setattr(ev, 'MERGE', merge)
    monkeypatch.setattr(ev, 'ROOT', tmp_path)
    monkeypatch.setattr(ev, 'load_models', lambda: (None, {}))
    monkeypatch.setattr(ev, 'pipeline_detections', lambda _: pytest.fail('no valid image'))
    out = tmp_path / 'reports' / 'local' / 'out'
    ev.main([str(input_path), '--zip', str(archive), '--out', str(out)])
    assert not (out / 'metrics.json').exists()
    assert 'không tạo metric' in capsys.readouterr().out


def test_cli_rejects_nonempty_output_without_loading_model(tmp_path, monkeypatch):
    import csv
    reviewed = row()
    source = tmp_path / 'review.csv'
    with source.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=reviewed.keys()); writer.writeheader(); writer.writerow(reviewed)
    monkeypatch.setattr(ev, 'REVIEW', source)
    monkeypatch.setattr(ev, 'ROOT', tmp_path)
    monkeypatch.setattr(ev, 'load_models', lambda: pytest.fail('must not load model'))
    out = tmp_path / 'reports' / 'local' / 'out'
    out.mkdir(parents=True)
    (out / 'metrics.json').write_text('old', encoding='utf-8')
    with pytest.raises(SystemExit):
        ev.main([str(source), '--zip', str(tmp_path / 'dummy.zip'), '--out', str(out)])
    assert (out / 'metrics.json').read_text(encoding='utf-8') == 'old'
