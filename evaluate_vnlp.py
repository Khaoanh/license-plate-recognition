"""Evaluate one labelled image directory without modifying the application pipeline.

Example: python evaluate_vnlp.py D:\\data\\detection\\one_row --limit 100
  --seed 42 --json report.json --csv report.csv --manifest selection.json
Use --manifest-in selection.json to replay a selection (paths are relative basenames).
VNLP README describes left-top and width-height, but examples appear xyxy.
Ground truth is temporarily assumed xyxy; visually verify annotations before use.
"""
import argparse
import csv
import json
import logging
import random
import re
from pathlib import Path

import cv2
import numpy as np

LOG = logging.getLogger("evaluate_vnlp")
EXTENSIONS = {".jpg", ".jpeg", ".png"}
NAME = re.compile(r"^\d+_\d+_\d+_([A-Za-z0-9]{7,9})_(\d+)_(\d+)_(\d+)_(\d+)$")


def normalize(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def parse_filename(filename, width, height):
    match = NAME.fullmatch(Path(filename).stem)
    if not match:
        raise ValueError("filename must be id_id_id_label_x1_y1_x2_y2")
    label = match.group(1).upper()
    if not any(c.isdigit() for c in label) or not any('A' <= c <= 'Z' for c in label):
        raise ValueError("label must contain ASCII letters and digits")
    box = tuple(map(int, match.groups()[1:]))
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("bbox must have positive area and lie inside image")
    return label, box


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def select_files(directory, limit=None, seed=0, manifest_in=None):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if manifest_in:
        if limit is not None:
            raise ValueError("--limit cannot be combined with --manifest-in")
        names = json.loads(Path(manifest_in).read_text(encoding="utf-8"))["files"]
        if not isinstance(names, list) or any(not isinstance(n, str) or Path(n).name != n or n in (".", "..") or '/' in n or '\\' in n for n in names):
            raise ValueError("manifest files must be basenames")
        if len(set(names)) != len(names):
            raise ValueError("manifest contains duplicate filenames")
        if any(not (directory / n).is_file() for n in names):
            raise ValueError("manifest references missing files")
        return names
    names = sorted(p.name for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if limit is not None and limit < len(names):
        names = sorted(random.Random(seed).sample(names, limit))
    return names


def pipeline_detections(image):
    """Use app's detector and its filtered crops, converting xywh to xyxy."""
    from app import preprocess
    detections = []
    for plate in preprocess.detect_all_plates(image):
        x, y, w, h = plate['bbox']
        detections.append({'bbox': (x, y, x + w, y + h), 'crop': plate['crop']})
    return detections


def recognize(crop, cnn, class_map):
    from app import preprocess
    candidates, _, _ = preprocess.segment_characters(crop)
    count = len(candidates)
    if count < 4:
        return "", count
    x = np.expand_dims(np.array([c['img'] for c in candidates], dtype="float32") / 255.0, -1)
    probs = cnn.predict(x, verbose=0)
    chars = [class_map[str(int(i))] for i in probs.argmax(axis=1)]
    return normalize(preprocess.post_process_vn_plate(chars, candidates)), count


def evaluate(directory, names, detector, reader, image_loader=None):
    if image_loader is None:
        def image_loader(path):
            try:
                return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            except (OSError, ValueError, cv2.error):
                return None
    rows = []
    tp = fp = fn = exact = edits = characters = invalid = 0
    for name in names:
        row = dict(filename=name, label="", prediction="", detection_count="", segmented_character_count="", gt_bbox="", detection_bbox="", iou="", exact_match="", end_to_end="", status="invalid", reason="")
        image = image_loader(Path(directory) / name)
        try:
            if image is None or image.size == 0:
                raise ValueError("image cannot be decoded")
            label, gt = parse_filename(name, image.shape[1], image.shape[0])
        except ValueError as exc:
            row['reason'] = str(exc)
            LOG.warning("invalid %s: %s", name, exc)
            invalid += 1
            rows.append(row)
            continue
        row.update(label=label, gt_bbox=json.dumps(gt), end_to_end=False)
        detections = detector(image)
        row['detection_count'] = len(detections)
        scores = [iou(gt, detection['bbox']) for detection in detections]
        best = max(range(len(scores)), key=scores.__getitem__) if scores else None
        if best is not None:
            row['detection_bbox'] = json.dumps(detections[best]['bbox'])
        if best is None or scores[best] < 0.5:
            fn += 1
            fp += len(detections)
            row.update(status="missing", iou=scores[best] if best is not None else 0.0)
        else:
            tp += 1
            fp += len(detections) - 1
            prediction, count = reader(detections[best]['crop'])
            prediction = normalize(prediction)
            distance = edit_distance(label, prediction)
            edits += distance
            characters += len(label)
            is_exact = prediction == label
            exact += is_exact
            row.update(status="detected" if prediction else "unreadable", prediction=prediction, iou=scores[best], segmented_character_count=count, exact_match=is_exact, end_to_end=is_exact)
        rows.append(row)
    valid = len(names) - invalid
    ratio = lambda n, d: n / d if d else None
    report = {
        "selected": len(names), "valid": valid, "invalid": invalid,
        "tp": tp, "fp": fp, "fn": fn,
        "precision_iou_0_5": ratio(tp, tp + fp), "recall_iou_0_5": ratio(tp, tp + fn),
        "matched_exact_count": exact, "matched_exact_match": ratio(exact, tp),
        "end_to_end_exact_match": ratio(exact, valid),
        "matched_edit_distance": edits, "matched_label_characters": characters,
        "matched_cer": ratio(edits, characters),
        "matched_character_accuracy": 1 - edits / characters if characters else None,
        "definitions": {
            "matching": "One GT per valid image; highest IoU detection >= 0.5 is TP; all other detections are FP; otherwise GT is FN and all detections are FP.",
            "text": "Uppercase ASCII alphanumeric only; unreadable matches count as empty predictions.",
            "matched_cer": "sum(Levenshtein(label, prediction)) / sum(len(label)) over matched images",
            "matched_character_accuracy": "1 - matched_cer (may be negative for insertions)",
            "end_to_end_exact_match": "exact matched predictions / valid images; misses count as incorrect",
            "undefined": "null when denominator is zero",
            "detector": "app.preprocess.detect_all_plates: YOLO with pipeline crop filtering and cached model; no full-image fallback",
            "ground_truth_bbox": "Temporarily interpreted as xyxy; VNLP README says left-top and width-height but examples appear xyxy. Visually verify annotations.",
            "csv": "bbox fields are JSON xyxy; detection_bbox is highest-IoU detection even below threshold. exact_match is blank without a match; end_to_end is false for misses; invalid metrics are blank."
        }}
    return report, rows


def load_models():
    from app.main import load_models as app_load_models
    return app_load_models()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--manifest-in', type=Path)
    parser.add_argument('--manifest', type=Path, required=True, help='output selection JSON')
    parser.add_argument('--json', type=Path, required=True, help='output metrics JSON')
    parser.add_argument('--csv', type=Path, required=True, help='output per-image CSV')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    outputs = [args.manifest, args.json, args.csv]
    if len({p.resolve() for p in outputs}) != 3 or any(p.resolve().parent == args.directory.resolve() for p in outputs):
        parser.error('output paths must be distinct and outside the input directory')
    names = select_files(args.directory, args.limit, args.seed, args.manifest_in)
    # Save the selection before loading models or inference, so a failed run is replayable.
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({'files': names}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    cnn, class_map = load_models()
    report, rows = evaluate(args.directory, names, pipeline_detections,
                            lambda crop: recognize(crop, cnn, class_map))
    report['input_directory'] = str(args.directory.resolve())
    report['seed'] = args.seed if not args.manifest_in else None
    args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    with args.csv.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'label', 'prediction', 'detection_count', 'segmented_character_count', 'gt_bbox', 'detection_bbox', 'iou', 'exact_match', 'end_to_end', 'status', 'reason'])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
