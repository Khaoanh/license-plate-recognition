import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('holdout', Path(__file__).with_name('run_holdout.py'))
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def test_near_boundaries_and_prefix():
    refs = {'1': [100]}
    assert h.near('1_80_1_ABC1234_0_0_1_1.jpg', refs)
    assert h.near('1_120_1_ABC1234_0_0_1_1.jpg', refs)
    assert not h.near('1_121_1_ABC1234_0_0_1_1.jpg', refs)
    assert not h.near('2_100_1_ABC1234_0_0_1_1.jpg', refs)


def test_metrics_and_empty():
    a = {'status': 'detected', 'detection_count': 2, 'end_to_end': True}
    b = {'status': 'missing', 'detection_count': 1, 'end_to_end': False}
    s = h.stats([a, b])
    assert (s['tp'], s['fp'], s['fn']) == (1, 2, 1)
    assert s['precision'] == 1/3 and s['recall'] == .5 and s['e2e_exact'] == .5
    assert h.stats([])['precision'] is None


def test_saved_manifest_exclusions():
    manifest = json.loads((h.HERE/'manifest.json').read_text(encoding='utf8'))
    refs = {}; file_hashes = set(); pixels = set()
    for group in h.GROUPS:
        names = json.loads((h.PARENT/'baseline'/f'{group}-manifest.json').read_text(encoding='utf8'))['files']
        for name in names:
            prefix, idx = h.source(name); refs.setdefault(prefix, []).append(idx)
            f, p = h.image_hashes(h.DATA/group/name); file_hashes.add(f); pixels.add(p)
    for group, expected in h.GROUPS.items():
        entries = manifest['groups'][group]
        assert len(entries) == expected
        for item in entries:
            assert not h.near(item['filename'], refs)
            f, p = h.image_hashes(h.DATA/group/item['filename'])
            assert (f,p) == (item['file_sha256'],item['pixel_sha256'])
            assert f not in file_hashes and p not in pixels
            file_hashes.add(f); pixels.add(p)
