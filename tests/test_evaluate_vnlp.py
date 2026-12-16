import json

import numpy as np
import pytest

import evaluate_vnlp as ev


def test_parser_and_boxes():
    assert ev.parse_filename('1_132_1_30a52984_449_207_543_262.jpg', 543, 262) == ('30A52984', (449, 207, 543, 262))
    for name in ['bad.jpg', '1_2_3_12345678_0_0_1_1.jpg', '1_2_3_30A52984_2_0_1_1.jpg', '1_2_3_30A52984_0_0_101_1.jpg', '1_2_3_30A52984_-1_0_1_1.jpg']:
        with pytest.raises(ValueError):
            ev.parse_filename(name, 100, 100)
    assert ev.iou((0, 0, 10, 10), (0, 0, 5, 10)) == 0.5
    assert ev.iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0
    assert ev.iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0


def test_text():
    assert ev.normalize('30a-529.84') == '30A52984'
    assert ev.edit_distance('kitten', 'sitting') == 3
    assert ev.edit_distance('', 'ABC') == 3


def test_metrics_and_invalid(caplog):
    names = [f'{i}_1_1_30A52984_0_0_10_10.jpg' for i in range(4)] + ['bad.jpg']
    boxes = [[(0, 0, 5, 10), (0, 0, 10, 10)], [(50, 50, 60, 60)], [(0, 0, 10, 10)], []]
    predictions = iter([[{'bbox': b, 'crop': b} for b in group] for group in boxes])
    texts = iter([('30a-529.84', 8), ('', 3)])
    report, rows = ev.evaluate('.', names, lambda image: next(predictions), lambda crop: next(texts),
                               lambda path: np.zeros((100, 100, 3), dtype=np.uint8))
    assert [r['status'] for r in rows] == ['detected', 'missing', 'unreadable', 'missing', 'invalid']
    assert 'invalid bad.jpg' in caplog.text
    assert (report['tp'], report['fp'], report['fn']) == (2, 2, 2)
    assert report['precision_iou_0_5'] == report['recall_iou_0_5'] == .5
    assert report['matched_exact_match'] == .5
    assert report['end_to_end_exact_match'] == .25
    assert report['matched_cer'] == .5
    assert report['matched_character_accuracy'] == .5
    assert rows[0]['iou'] == 1 and rows[0]['detection_count'] == 2
    assert rows[0]['segmented_character_count'] == 8 and rows[0]['exact_match'] is True and rows[0]['end_to_end'] is True
    assert rows[2]['segmented_character_count'] == 3 and rows[2]['exact_match'] is False
    assert rows[1]['exact_match'] == '' and rows[1]['end_to_end'] is False
    assert json.loads(rows[0]['gt_bbox']) == [0, 0, 10, 10]
    assert json.loads(rows[1]['detection_bbox']) == [50, 50, 60, 60]
    assert rows[4]['end_to_end'] == '' and rows[4]['reason']


def test_bad_image_and_empty_metrics():
    report, rows = ev.evaluate('.', ['bad.jpg'], lambda image: pytest.fail('detector called'), None, lambda path: None)
    assert rows[0]['reason'] == 'image cannot be decoded'
    assert report['valid'] == 0 and report['matched_cer'] is None and report['precision_iou_0_5'] is None


def test_selection_manifest(tmp_path):
    for i in range(10):
        (tmp_path / f'{i}.jpg').touch()
    names = ev.select_files(tmp_path, 4, 42)
    assert names == ev.select_files(tmp_path, 4, 42)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'files': names}), encoding='utf-8')
    assert ev.select_files(tmp_path, manifest_in=manifest) == names
    manifest.write_text(json.dumps({'files': ['../escape.jpg']}), encoding='utf-8')
    with pytest.raises(ValueError):
        ev.select_files(tmp_path, manifest_in=manifest)


def test_pipeline_detector_and_recognizer(monkeypatch):
    from app import preprocess
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    crop = image[2:7, 3:10]
    called = []
    def detect(img):
        assert img is image
        called.append(True)
        return [{'bbox': (3, 2, 7, 5), 'crop': crop}]
    monkeypatch.setattr(preprocess, 'detect_all_plates', detect)
    detections = ev.pipeline_detections(image)
    assert called and detections[0]['bbox'] == (3, 2, 10, 7)
    assert detections[0]['crop'] is crop
    monkeypatch.setattr(preprocess, 'segment_characters', lambda c: ([{'img': np.zeros((28, 28))}] * 4, None, None))
    monkeypatch.setattr(preprocess, 'post_process_vn_plate', lambda chars, cands: ''.join(chars))
    class CNN:
        def predict(self, x, verbose=0):
            assert x.shape == (4, 28, 28, 1)
            return np.ones((4, 1))
    assert ev.recognize(crop, CNN(), {'0': 'A'}) == ('AAAA', 4)
    monkeypatch.setattr(preprocess, 'segment_characters', lambda c: ([{}] * 3, None, None))
    assert ev.recognize(crop, CNN(), {'0': 'A'}) == ('', 3)


def test_load_models_uses_app_loader(monkeypatch):
    from app import main, preprocess
    cnn, class_map, detector = object(), {}, object()
    def load():
        preprocess._yolo_detector = detector
        return cnn, class_map
    monkeypatch.setattr(main, 'load_models', load)
    monkeypatch.setattr(preprocess, '_yolo_detector', None)
    assert ev.load_models() == (cnn, class_map)
    assert preprocess._yolo_detector is detector


def test_cli_csv(monkeypatch, tmp_path):
    import csv
    directory = tmp_path / 'images'
    directory.mkdir()
    name = '1_1_1_30A52984_0_0_10_10.jpg'
    (directory / name).touch()
    monkeypatch.setattr(ev, 'load_models', lambda: (object(), {}))
    monkeypatch.setattr(ev.cv2, 'imdecode', lambda *args: np.zeros((20, 20, 3), dtype=np.uint8))
    monkeypatch.setattr(ev, 'pipeline_detections', lambda image: [{'bbox': (0, 0, 10, 10), 'crop': image}])
    monkeypatch.setattr(ev, 'recognize', lambda *args: ('', 3))
    ev.main([str(directory), '--json', str(tmp_path / 'r.json'), '--csv', str(tmp_path / 'r.csv'), '--manifest', str(tmp_path / 'm.json')])
    with (tmp_path / 'r.csv').open(encoding='utf-8-sig', newline='') as f:
        row = next(csv.DictReader(f))
    assert row['detection_count'] == '1' and row['segmented_character_count'] == '3'
    assert row['exact_match'] == row['end_to_end'] == 'False'
    assert json.loads(row['detection_bbox']) == [0, 0, 10, 10]


def test_manifest_saved_when_model_loading_fails(monkeypatch, tmp_path):
    directory = tmp_path / 'images'
    directory.mkdir()
    name = '1_1_1_30A52984_0_0_10_10.jpg'
    (directory / name).touch()
    def fail():
        raise RuntimeError('model unavailable')
    monkeypatch.setattr(ev, 'load_models', fail)
    manifest = tmp_path / 'manifest.json'
    with pytest.raises(RuntimeError, match='model unavailable'):
        ev.main([str(directory), '--json', str(tmp_path / 'r.json'), '--csv', str(tmp_path / 'r.csv'), '--manifest', str(manifest)])
    assert json.loads(manifest.read_text(encoding='utf-8'))['files'] == [name]
    assert not (tmp_path / 'r.json').exists()
