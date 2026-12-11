"""Prepare a reviewed YOLO train/validation dataset; never infer boxes.

Annotations CSV: relative_path,sha256,width,height,boxes_xyxy,
location_confirmed,all_plates_confirmed,bbox_rule_confirmed. boxes_xyxy is a
JSON array of [x1,y1,x2,y2] pixel coordinates, covering every visible plate.
All three confirmation fields must be 'true'. Exactly one row per selected
train/validation image is required. Test and quarantine contain metadata only.
See --help. This tool does not approve data, freeze test, or train a model.
"""
import argparse
import csv
import ctypes
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import tempfile

from PIL import Image

BASE = Path(__file__).resolve().parent / "reports" / "local"
DRAFT = BASE / "vnlp-draft-split-v2"
FIELDS = ("relative_path", "group_id", "label", "sha256")
ANN_FIELDS = ("relative_path", "sha256", "width", "height", "boxes_xyxy",
              "location_confirmed", "all_plates_confirmed", "bbox_rule_confirmed")


def fail(message):
    raise ValueError(message)


def safe_path(value):
    if not value or "\\" in value or "\x00" in value or PureWindowsPath(value).drive:
        fail(f"Invalid relative_path: {value!r}")
    p = PurePosixPath(value)
    if p.is_absolute() or any(part in (".", "..", "") for part in value.split("/")):
        fail(f"Invalid relative_path: {value!r}")
    return value


def read_csv(path, fields, content=None):
    if content is None:
        content = Path(path).read_bytes()
    with io.StringIO(content.decode("utf-8-sig"), newline="") as f:
        reader = csv.DictReader(f, restkey="__extra__")
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or not set(fields) <= set(reader.fieldnames):
            fail(f"Missing or duplicate CSV headers: {path}")
        rows = []
        for row in reader:
            if "__extra__" in row or any(row.get(k) is None or not row[k].strip() for k in fields):
                fail(f"Missing or extra CSV fields: {path}:{reader.line_num}")
            rows.append(row)
        if not rows:
            fail(f"Empty CSV: {path}")
        return rows


def metadata(path, content=None):
    rows = read_csv(path, FIELDS, content)
    seen_paths = set()
    for row in rows:
        p = safe_path(row["relative_path"])
        if p in seen_paths:
            fail(f"Duplicate path in {path}: {p}")
        seen_paths.add(p)
        for k in ("group_id", "label", "sha256"):
            row[k] = row[k].strip()
        row["label"] = row["label"].upper()
        row["sha256"] = row["sha256"].lower()
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            fail(f"Invalid sha256: {p}")
    return rows


def ensure_disjoint(sets):
    for i, (name, rows) in enumerate(sets):
        for other, theirs in sets[:i]:
            for field in FIELDS:
                overlap = {r[field] for r in rows} & {r[field] for r in theirs}
                if overlap:
                    fail(f"{name} overlaps {other} on {field}")


def source_file(root, relative):
    path = root
    for part in PurePosixPath(relative).parts:
        path = path / part
        if path.is_symlink():
            fail(f"Symlink in source path: {relative}")
    if not path.is_file() or not path.resolve().is_relative_to(root):
        fail(f"Missing or unsafe source: {relative}")
    return path


def checked_image(root, row, annotation):
    relative = row["relative_path"]
    data = source_file(root, relative).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        fail(f"Image hash mismatch: {relative}")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height = image.size
            fmt = image.format
    except Exception as exc:
        raise ValueError(f"Invalid image: {relative}") from exc
    if fmt not in ("JPEG", "PNG"):
        fail(f"Unsupported image format: {relative}")
    if annotation["width"] != str(width) or annotation["height"] != str(height):
        fail(f"Image dimensions mismatch: {relative}")
    return data, width, height, {"JPEG": ".jpg", "PNG": ".png"}[fmt]


def validate_annotation(a, row):
    p = row["relative_path"]
    if a["sha256"].lower() != row["sha256"]:
        fail(f"Annotation hash mismatch: {p}")
    if any(a[k].strip().lower() != "true" for k in ANN_FIELDS[-3:]):
        fail(f"Missing human confirmation: {p}")
    if not re.fullmatch(r"[1-9][0-9]*", a["width"]) or not re.fullmatch(r"[1-9][0-9]*", a["height"]):
        fail(f"Invalid dimensions: {p}")
    w, h = int(a["width"]), int(a["height"])
    try:
        boxes = json.loads(a["boxes_xyxy"], parse_constant=lambda x: fail("Non-finite box"))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid boxes JSON: {p}") from exc
    if not isinstance(boxes, list) or not boxes:
        fail(f"At least one reviewed box required: {p}")
    lines = []
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
            fail(f"Invalid box: {p}")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            fail(f"Box outside image or empty: {p}")
        values = [f"{v:.10f}" for v in ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)]
        cx, cy, bw, bh = map(float, values)
        # Rounding each coordinate independently can move an edge by at most
        # 0.75e-10; tolerate 1e-10 only for that serialization error.
        tolerance = 1e-10
        if bw <= 0 or bh <= 0 or any(edge < -tolerance or edge > 1 + tolerance for edge in
                                      (cx - bw/2, cx + bw/2, cy - bh/2, cy + bh/2)):
            fail(f"Box invalid after YOLO rounding: {p}")
        lines.append("0 " + " ".join(values))
    return "\n".join(lines) + "\n"


def publish(src, dst):
    # Windows rename fails if destination exists. Linux renameat2 NOREPLACE
    # provides the same guarantee even if another process creates it concurrently.
    if os.name == "nt":
        os.rename(src, dst)
    else:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renameat2", None)
        if fn is None:
            fail("Atomic no-overwrite rename is unavailable on this platform")
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        if fn(-100, os.fsencode(src), -100, os.fsencode(dst), 1) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), str(dst))


def prepare(root, train, val, test, quarantine, annotations, output):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        fail("Dataset root is not a directory")
    base = BASE.resolve(strict=True)
    output = Path(output).absolute()
    # Existing, resolved parent prevents escaping through symlinks; do not create
    # parents, so failures never leave an output directory behind.
    parent = output.parent.resolve(strict=True)
    if not parent.is_relative_to(base) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", output.name) or output.name in (".", ".."):
        fail("Output must be a safely named subdirectory of reports/local")
    output = parent / output.name
    if output.exists() or output.is_symlink():
        fail("Output already exists")
    inputs = {"train": train, "val": val, "test": test, "quarantine": quarantine, "annotations": annotations}
    snapshots = {name: Path(path).read_bytes() for name, path in inputs.items()}
    splits = [(name, metadata(inputs[name], snapshots[name])) for name in ("train", "val", "test", "quarantine")]
    ensure_disjoint(splits)
    reviewed = read_csv(annotations, ANN_FIELDS, snapshots["annotations"])
    indexed = {}
    for a in reviewed:
        p = safe_path(a["relative_path"])
        if p in indexed:
            fail(f"Duplicate annotation: {p}")
        indexed[p] = a
    selected = {r["relative_path"] for _, rows in splits[:2] for r in rows}
    if set(indexed) != selected:
        fail("Annotations must match train/val paths exactly; missing or extra rows")
    # Validate all inputs before creating a build directory.
    for _, rows in splits[:2]:
        for row in rows:
            a = indexed[row["relative_path"]]
            validate_annotation(a, row)
            checked_image(root, row, a)
    temporary = Path(tempfile.mkdtemp(prefix=".yolo-build-", dir=parent))
    try:
        with (temporary / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["split", *FIELDS, "width", "height", "image", "label_file", "label_sha256", "human_confirmed"])
            writer.writeheader()
            for split, rows in splits[:2]:
                image_dir = temporary / split / "images"
                label_dir = temporary / split / "labels"
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                for row in rows:
                    a = indexed[row["relative_path"]]
                    labels = validate_annotation(a, row)
                    data, w, h, ext = checked_image(root, row, a)
                    name = hashlib.sha256(row["relative_path"].encode("utf-8")).hexdigest()
                    image_name, label_name = f"{split}/images/{name}{ext}", f"{split}/labels/{name}.txt"
                    (temporary / image_name).write_bytes(data)
                    label_bytes = labels.encode("utf-8")
                    (temporary / label_name).write_bytes(label_bytes)
                    writer.writerow(dict(split=split, **{k: row[k] for k in FIELDS}, width=w, height=h, image=image_name, label_file=label_name, label_sha256=hashlib.sha256(label_bytes).hexdigest(), human_confirmed="true"))
        audit = {
            "schema": "yolo-trainval-audit-v1",
            "checker": {"name": "prepare_yolo_trainval", "version": 1,
                        "checks": ["relative_path", "group_id", "label", "sha256"],
                        "scope": "technical metadata disjointness only; test independence not established"},
            "input_manifest_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in snapshots.items()},
            "manifest_sha256": hashlib.sha256((temporary / "manifest.csv").read_bytes()).hexdigest(),
            "train_count": len(splits[0][1]), "val_count": len(splits[1][1]),
        }
        (temporary / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        # Relative paths allow copying the entire folder to Colab.
        (temporary / "data.yaml").write_text("path: .\ntrain: train/images\nval: val/images\nnames:\n  0: license_plate\n", encoding="utf-8")
        publish(temporary, output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", required=True, help="Root containing manifest relative paths")
    parser.add_argument("--annotations", required=True, help="Human-reviewed annotations CSV, train + val only")
    parser.add_argument("--output", required=True, help="New directory under reports/local; parent must exist")
    for flag, filename in (("train", "draft_train.csv"), ("val", "draft_validation.csv"), ("test", "draft_test_not_frozen.csv"), ("quarantine", "quarantine_multiple_labels.csv")):
        parser.add_argument("--" + flag, default=str(DRAFT / filename), help=f"Metadata CSV (default: {filename})")
    args = parser.parse_args()
    try:
        prepare(args.dataset_root, args.train, args.val, args.test, args.quarantine, args.annotations, args.output)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Prepared train/val only: {args.output}")


if __name__ == "__main__":
    main()
