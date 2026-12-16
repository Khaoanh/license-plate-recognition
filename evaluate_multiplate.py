"""Evaluate explicitly reviewed multi-plate locations without changing the app.

Example: python evaluate_multiplate.py reviewed.csv --zip "Thư mục mới/YOLO.zip" --out reports/local/multi-eval --ocr
The CSV must be exported by multi-review UI v2. Local filenames, images and
plate texts are sensitive. Output is restricted to ignored reports/local/.
OCR is optional and uses only explicitly confirmed plate texts. A geometric
merge warning is only a suspicion, NOT a confirmed error; visually review it.
"""
import argparse
import csv
import importlib.util
import json
import logging
import math
from pathlib import Path, PurePosixPath
import zipfile

import cv2
import numpy as np
from evaluate_vnlp import iou, edit_distance, normalize, pipeline_detections, recognize, load_models

ROOT = Path(__file__).resolve().parent
REVIEW = ROOT / 'reports/local/vnlp-one-row-investigation/multi-review/review.csv'
MERGE = ROOT / 'reports/local/vnlp-one-row-investigation/merge_trial.py'
META = ('review_image', 'source_image', 'source_labels', 'width', 'height', 'box_count', 'labeled_boxes_xyxy')
LOG = logging.getLogger(__name__)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError('missing or duplicate CSV headers')
        rows = list(reader)
        if any(None in r or any(v is None for v in r.values()) for r in rows):
            raise ValueError('invalid CSV row length')
        return rows


def safe_source(name, kind):
    p = PurePosixPath(name)
    parts = name.split('/')
    if '\\' in name or any(x in ('', '.', '..') for x in parts) or len(parts) < 4 or parts[:2] != ['LP_detection', kind] or p.is_absolute() or ':' in name:
        raise ValueError('unsafe source path')
    return name


def validate_row(row, trusted):
    if any(row.get(k) != trusted.get(k) or k not in row or k not in trusted for k in META):
        raise ValueError('source metadata differs from trusted review.csv')
    safe_source(row['source_image'], 'images')
    safe_source(row['source_labels'], 'labels')
    if row.get('review_location_confirmed') != 'true' or row.get('review_uncertain') != 'false' or row.get('review_missing_boxes', '').strip() or row.get('review_status') != 'CONFIRMED' or 'review_missing_boxes' not in row:
        raise ValueError('location not explicitly confirmed')
    w, h, n = (int(row[k]) for k in ('width', 'height', 'box_count'))
    boxes = json.loads(row['labeled_boxes_xyxy'])
    if w <= 0 or h <= 0 or n < 0 or not isinstance(boxes, list) or len(boxes) != n:
        raise ValueError('invalid dimensions or box count')
    for b in boxes:
        if not isinstance(b, list) or len(b) != 4 or any(type(x) not in (int, float) or not math.isfinite(x) for x in b) or not (0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h):
            raise ValueError('invalid box')
    return boxes


def ocr_labels(row, n):
    try:
        statuses = json.loads(row['review_ocr_statuses_json'])
        texts = json.loads(row['review_plate_texts_json'])
        if not isinstance(statuses, list) or not isinstance(texts, list) or len(statuses) != n or len(texts) != n or any(s not in ('confirmed', 'unconfirmed', 'unreadable') for s in statuses) or any(not isinstance(t, str) for t in texts):
            raise ValueError('invalid OCR arrays')
        return [normalize(t) if s == 'confirmed' and normalize(t) else None for s, t in zip(statuses, texts)], True
    except (KeyError, ValueError, TypeError):
        return [None] * n, False


def match_boxes(gt, detections, threshold=0.5):
    """Successive shortest augmenting paths: maximum cardinality then maximum IoU."""
    n, m = len(gt), len(detections)
    graph = [[] for _ in range(n + m + 2)]
    source, sink = n + m, n + m + 1
    def edge(a, b, cost):
        graph[a].append([b, len(graph[b]), 1, cost])
        graph[b].append([a, len(graph[a])-1, 0, -cost])
    for i in range(n): edge(source, i, 0)
    for j in range(m): edge(n+j, sink, 0)
    for i, a in enumerate(gt):
        for j, b in enumerate(detections):
            score = iou(a, b)
            if score >= threshold: edge(i, n+j, -score)
    while True:
        dist = [float('inf')] * len(graph); dist[source] = 0
        prev = [None] * len(graph)
        for _ in range(len(graph)-1):
            changed = False
            for u in range(len(graph)):
                if dist[u] == float('inf'): continue
                for k, (v, rev, cap, cost) in enumerate(graph[u]):
                    if cap and dist[u] + cost < dist[v] - 1e-12:
                        dist[v] = dist[u] + cost; prev[v] = (u, k); changed = True
            if not changed: break
        if prev[sink] is None: break
        v = sink
        while v != source:
            u, k = prev[v]; e = graph[u][k]; e[2] = 0; graph[v][e[1]][2] = 1; v = u
    return [(i, e[0]-n) for i in range(n) for e in graph[i] if n <= e[0] < n+m and e[2] == 0]


def suspicious(box, members, gt):
    if len(members) < 2: return False
    def covered(g):
        area = (g[2]-g[0])*(g[3]-g[1])
        return max(0, min(box[2],g[2])-max(box[0],g[0])) * max(0, min(box[3],g[3])-max(box[1],g[1])) / area
    return sum(covered(g) >= .5 for g in gt) >= 2


def branch_metrics(gt, labels, detections, reader):
    matches = match_boxes(gt, [d['bbox'] for d in detections])
    by_gt = dict(matches)
    result = {'tp': len(matches), 'fp': len(detections)-len(matches), 'fn': len(gt)-len(matches), 'ocr_eligible': sum(x is not None for x in labels), 'ocr_matched': 0, 'ocr_exact': 0, 'ocr_edits': 0, 'ocr_characters': 0, 'e2e_edits': 0, 'e2e_characters': 0}
    for i, label in enumerate(labels):
        if label is None: continue
        pred = ''
        if i in by_gt:
            pred = normalize(reader(detections[by_gt[i]]['crop'])[0])
            result['ocr_matched'] += 1
            result['ocr_exact'] += pred == label
            result['ocr_edits'] += edit_distance(label, pred)
            result['ocr_characters'] += len(label)
        result['e2e_edits'] += edit_distance(label, pred)
        result['e2e_characters'] += len(label)
    return result


def annotate(image, gt, detections, box, members, path):
    before = image.copy(); after = image.copy()
    def draw(im, b, color):
        cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), color, 2)
    for g in gt:
        draw(before, g, (0,255,0)); draw(after, g, (0,255,0))
    for i in members: draw(before, detections[i]['bbox'], (0,0,255))
    draw(after, box, (255,0,0))
    cv2.putText(before, 'BEFORE: GT green, members red', (10,25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
    cv2.putText(after, 'AFTER: GT green, union blue', (10,25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
    ok, data = cv2.imencode('.jpg', np.concatenate((before, after), axis=1))
    if not ok: raise ValueError('cannot encode annotation')
    data.tofile(str(path))


def run(rows, trusted_rows, archive, detector, reader, merged_boxes, out, use_ocr=False):
    trusted = {r['review_image']: r for r in trusted_rows}
    if len(trusted) != len(trusted_rows): raise ValueError('duplicate trusted image')
    counts = {'rows': len(rows), 'valid_location': 0, 'excluded_location_or_invalid': 0, 'ocr_invalid_rows': 0, 'ocr_confirmed_boxes': 0, 'ocr_excluded_boxes': 0, 'suspicious_groups': 0, 'suspicious_images': 0}
    totals = {k: {'tp': 0, 'fp': 0, 'fn': 0} for k in ('original', 'merge')}; exclusions = []; split_counts = {}
    # Duplicates are all excluded, rather than allowing double-counting.
    duplicates = {r.get('review_image') for r in rows if sum(x.get('review_image') == r.get('review_image') for x in rows) > 1}
    for index, row in enumerate(rows):
        try:
            key = row.get('review_image')
            if key in duplicates or key not in trusted: raise ValueError('duplicate or unknown review image')
            gt = validate_row(row, trusted[key])
            info = archive.getinfo(row['source_image'])
            if sum(i.filename == info.filename for i in archive.infolist()) != 1: raise ValueError('duplicate ZIP member')
            image = cv2.imdecode(np.frombuffer(archive.read(info), np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (int(row['height']), int(row['width'])): raise ValueError('image decode or dimensions invalid')
        except (ValueError, KeyError, TypeError, zipfile.BadZipFile, cv2.error) as exc:
            counts['excluded_location_or_invalid'] += 1; exclusions.append({'row': index+2, 'review_image': row.get('review_image'), 'reason': str(exc)}); LOG.warning('excluded row %s: %s', index+2, exc); continue
        counts['valid_location'] += 1
        labels, valid_ocr = ocr_labels(row, len(gt))
        if not valid_ocr: counts['ocr_invalid_rows'] += 1
        counts['ocr_confirmed_boxes'] += sum(x is not None for x in labels)
        counts['ocr_excluded_boxes'] += sum(x is None for x in labels)
        split = row['source_image'].split('/')[2]
        split_counts[split] = split_counts.get(split, 0) + 1
        if not use_ocr: labels = [None] * len(gt)
        det = detector(image)
        groups = merged_boxes([d['bbox'] for d in det])
        merged = [{'bbox': box, 'crop': image[int(box[1]):int(box[3]), int(box[0]):int(box[2])]} for box, _ in groups]
        warnings = [(box, members) for box, members in groups if suspicious(box, members, gt)]
        counts['suspicious_groups'] += len(warnings); counts['suspicious_images'] += bool(warnings)
        for j, (box, members) in enumerate(warnings): annotate(image, gt, det, box, members, out / f'suspected-{index:04}-{j:03}.jpg')
        for name, detections in [('original', det), ('merge', merged)]:
            metrics = branch_metrics(gt, labels, detections, reader)
            for k, v in metrics.items(): totals[name][k] = totals[name].get(k, 0) + v
    for result in totals.values():
        def ratio(a, b): return a / b if b else None
        result['precision'] = ratio(result.get('tp',0), result.get('tp',0)+result.get('fp',0))
        result['recall'] = ratio(result.get('tp',0), result.get('tp',0)+result.get('fn',0))
        for prefix, den in [('matched', result.get('ocr_matched',0)), ('e2e', result.get('ocr_eligible',0))]:
            result[prefix+'_exact'] = ratio(result.get('ocr_exact',0), den)
            chars = result.get('ocr_characters' if prefix == 'matched' else 'e2e_characters',0)
            cer = ratio(result.get('ocr_edits' if prefix == 'matched' else 'e2e_edits',0), chars)
            result[prefix+'_cer'] = cer; result[prefix+'_character_accuracy'] = 1-cer if cer is not None else None
    return {'counts': counts, 'valid_images_by_source_split': split_counts, 'branches': totals, 'exclusions': exclusions, 'assumptions': {'matching': 'one-to-one IoU >= 0.5, maximum cardinality then total IoU; partial overlaps below threshold are unmatched; extra detections are FP and missing GT are FN', 'ocr': 'only explicit confirmed OCR; normalized ASCII alphanumeric; matched metrics exclude missed GT; end-to-end misses predict empty string; character accuracy = 1-CER, may be negative; null denotes zero denominator', 'suspicion': 'merged groups of 2+ members whose union covers >=50% of area of each of at least 2 GT boxes are POSSIBLE cross-plate merges, NOT confirmed; visually review saved before/after images. No warning does not prove safety.', 'sensitive': 'filenames, plate texts and annotations are sensitive local data', 'ocr_enabled': use_ocr}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv', type=Path, help='UI v2 review CSV; only confirmed locations are evaluated')
    parser.add_argument('--zip', type=Path, required=True, help='source YOLO ZIP containing LP_detection/images/...')
    parser.add_argument('--out', type=Path, required=True, help='ignored output directory under reports/local')
    parser.add_argument('--ocr', action='store_true', help='evaluate only explicitly confirmed OCR labels')
    args = parser.parse_args(argv); logging.basicConfig(level=logging.INFO)
    out = args.out.resolve(); local = (ROOT / 'reports/local').resolve()
    if not out.is_relative_to(local) or out == local: parser.error('--out must be a subdirectory of reports/local')
    rows, trusted = read_csv(args.csv), read_csv(REVIEW)
    trusted_by_id = {r['review_image']: r for r in trusted}
    if len(trusted_by_id) != len(trusted): raise ValueError('duplicate trusted image')
    ids = [r.get('review_image') for r in rows]
    eligible = 0
    for row in rows:
        try:
            key = row.get('review_image')
            if ids.count(key) != 1 or key not in trusted_by_id: continue
            validate_row(row, trusted_by_id[key]); eligible += 1
        except (ValueError, KeyError, TypeError):
            continue
    if not eligible:
        print('Không có ảnh được xác nhận vị trí hợp lệ; không chạy model hoặc tạo metric.')
        return
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error('--out must be a new or empty directory to avoid stale results')
    # Load through the application to configure the same detector and model paths.
    model = load_models()
    spec = importlib.util.spec_from_file_location('local_merge_trial', MERGE)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    out.mkdir(parents=True, exist_ok=True)
    reader = (lambda crop: recognize(crop, *model)) if args.ocr else (lambda crop: ('', 0))
    with zipfile.ZipFile(args.zip) as archive:
        report = run(rows, trusted, archive, pipeline_detections, reader, module.merged_boxes, out, args.ocr)
    if report['counts']['valid_location'] == 0:
        print('Không có ảnh hợp lệ sau kiểm tra nguồn và kích thước; không tạo metric.')
        return
    (out / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
