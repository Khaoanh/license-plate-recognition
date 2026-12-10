"""Local exploratory development holdout; fixed merge rule imported unchanged."""
import csv
import hashlib
import importlib.util
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from evaluate_vnlp import evaluate, iou, load_models, parse_filename, pipeline_detections, recognize

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
DATA = Path(r'D:\data\detection')
GROUPS = {'one_row': 100, 'two_rows': 20, 'two_rows_label_xe_may': 20}
SEED = 20261210


def sha(data):
    return hashlib.sha256(data).hexdigest()


def image_hashes(path):
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('decode failed: ' + str(path))
    # Include shape/dtype so pixel byte streams of different dimensions cannot collide.
    return sha(data), sha(str((image.shape, str(image.dtype))).encode() + image.tobytes())


def source(name):
    parts = Path(name).stem.split('_')
    if len(parts) != 8 or not all(x.isdigit() for x in parts[:3]):
        raise ValueError('unexpected filename: ' + name)
    return parts[0], int(parts[1])


def near(name, refs):
    prefix, index = source(name)
    return any(abs(index - old) <= 20 for old in refs.get(prefix, ()))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def csvout(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def select():
    refs, hashes = {}, [set(), set()]
    for group in GROUPS:
        names = json.loads((PARENT / 'baseline' / (group + '-manifest.json')).read_text(encoding='utf-8'))['files']
        for name in names:
            prefix, index = source(name); refs.setdefault(prefix, []).append(index)
            for collection, value in zip(hashes, image_hashes(DATA / group / name)):
                collection.add(value)
    rng = random.Random(SEED)
    selection, audit = {}, {}
    for group, count in GROUPS.items():
        names = sorted(p.name for p in (DATA / group).iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png'})
        rng.shuffle(names); chosen = []; skipped = {'near_baseline': 0, 'duplicate_hash': 0, 'invalid': 0}
        for name in names:
            try:
                if near(name, refs):
                    skipped['near_baseline'] += 1; continue
                path = DATA / group / name
                data = path.read_bytes(); image = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
                if image is None: raise ValueError('decode failed')
                parse_filename(name, image.shape[1], image.shape[0])
                values = (sha(data), sha(str((image.shape, str(image.dtype))).encode() + image.tobytes()))
                if any(value in collection for value, collection in zip(values, hashes)):
                    skipped['duplicate_hash'] += 1; continue
                for collection, value in zip(hashes, values): collection.add(value)
                chosen.append({'filename': name, 'file_sha256': values[0], 'pixel_sha256': values[1]})
                if len(chosen) == count: break
            except (ValueError, OSError, cv2.error):
                skipped['invalid'] += 1
        if len(chosen) != count: raise RuntimeError(f'{group}: only {len(chosen)} eligible')
        selection[group] = chosen; audit[group] = skipped
    return selection, audit


def stats(rows):
    n = len(rows); tp = sum(r['status'] in ('detected', 'unreadable') for r in rows)
    fp = sum(int(r['detection_count']) - int(r['status'] in ('detected', 'unreadable')) for r in rows)
    exact = sum(bool(r['end_to_end']) for r in rows)
    return {'n': n, 'tp': tp, 'fp': fp, 'fn': n-tp, 'precision': tp/(tp+fp) if tp+fp else None,
            'recall': tp/n if n else None, 'exact_count': exact, 'e2e_exact': exact/n if n else None}


def main():
    started = datetime.now(timezone.utc).isoformat()
    merge_path = PARENT / 'merge_trial.py'
    merge_hash = sha(merge_path.read_bytes())
    spec = importlib.util.spec_from_file_location('merge_trial', merge_path)
    trial = importlib.util.module_from_spec(spec); spec.loader.exec_module(trial)
    selection, audit = select()
    dump(HERE / 'manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED, 'data_root': str(DATA), 'groups': selection, 'exclusion_counts': audit,
        'source_exclusion': 'across all baseline groups: first numeric prefix and second numeric index within +/-20; not proof of independent scene or vehicle', 'pixel_hash': 'sha256 of string (shape,dtype) plus decoded BGR bytes'})
    cnn, classes = load_models()
    details, changes, summary = [], [], {}
    for group, entries in selection.items():
        before, after, raw_counts = [], [], []
        for item in entries:
            name = item['filename']; path = DATA / group / name
            image = cv2.imdecode(np.fromfile(str(path), np.uint8), 1)
            detections = pipeline_detections(image)
            boxes = [d['bbox'] for d in detections]
            merged = [{'bbox': box, 'crop': image[box[1]:box[3], box[0]:box[2]]} for box, _ in trial.merged_boxes(boxes)]
            reader = lambda crop: recognize(crop, cnn, classes)
            _, a = evaluate(DATA / group, [name], lambda _: detections, reader, lambda _: image)
            _, b = evaluate(DATA / group, [name], lambda _: merged, reader, lambda _: image)
            a, b = a[0], b[0]; before.append(a); after.append(b); raw_counts.append(len(boxes))
            partial = len(boxes) == 1 and 0 < float(a['iou']) < .5
            details.append({'group': group, 'filename': name, 'gt_rows_assumed': 1 if group == 'one_row' else 2,
                            'raw_count': len(boxes), 'single_partial_iou_below_0_5': partial,
                            'before': json.dumps(a, ensure_ascii=False), 'after': json.dumps(b, ensure_ascii=False)})
            a_tp = a['status'] in ('detected','unreadable'); b_tp = b['status'] in ('detected','unreadable')
            if a_tp != b_tp or bool(a['end_to_end']) != bool(b['end_to_end']):
                review = HERE / 'images'; review.mkdir(exist_ok=True)
                outnames = []
                for mode, row in [('before',a),('after',b)]:
                    vis = image.copy()
                    for val, color in [(row['gt_bbox'], (0,255,0)), (row['detection_bbox'], (0,0,255))]:
                        if val:
                            x1,y1,x2,y2 = map(int,json.loads(val)); cv2.rectangle(vis,(x1,y1),(x2,y2),color,2)
                    outname = f'{group}_{len(before):03}_{mode}.jpg'; ok, data = cv2.imencode('.jpg', vis)
                    if not ok: raise RuntimeError('image encoding failed')
                    data.tofile(str(review / outname)); outnames.append(outname)
                changes.append({'group':group, 'filename':name, 'before_tp':a_tp, 'after_tp':b_tp, 'before_exact':a['end_to_end'], 'after_exact':b['end_to_end'], 'before_image':outnames[0], 'after_image':outnames[1]})
        subgroup = {}
        for label, predicate in [('all',lambda n,a:True), ('raw_0',lambda n,a:n==0), ('raw_1',lambda n,a:n==1), ('raw_multiple',lambda n,a:n>1), ('single_partial_iou_below_0_5',lambda n,a:n==1 and 0<float(a['iou'])<.5)]:
            indices = [i for i,(n,a) in enumerate(zip(raw_counts,before)) if predicate(n,a)]
            x = stats([before[i] for i in indices]); y = stats([after[i] for i in indices])
            subgroup[label] = {'before':x, 'after':y, 'delta':{k: (y[k]-x[k] if y[k] is not None and x[k] is not None else None) for k in ('precision','recall','e2e_exact')}}
        summary[group] = subgroup
        print(group, json.dumps(subgroup['all']), flush=True)
    csvout(HERE/'details.csv', details); csvout(HERE/'changes.csv', changes)
    dump(HERE/'results.json', {'started_utc':started, 'finished_utc':datetime.now(timezone.utc).isoformat(), 'merge_trial_sha256_before':merge_hash, 'merge_trial_sha256_after':sha(merge_path.read_bytes()),
        'manifest_sha256':sha((HERE/'manifest.json').read_bytes()), 'seed':SEED, 'summary':summary,
        'limits':['Development holdout, not frozen, not known independent of train, scene or vehicle.', 'One GT assumed per image, GT row count from directory, xyxy interpretation unverified; multi-GT not verified.', 'Raw count is pipeline-filtered detector boxes, not pre-filter YOLO output.', 'Single partial means exactly one box with 0 < IoU < 0.5; no claim that it is a true plate.', 'Images contain plate data and must not be committed.']})


if __name__ == '__main__': main()
