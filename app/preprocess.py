import os
import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMG_SIZE = 28
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = os.path.join(os.path.dirname(BASE_DIR), 'models', 'yolo_plate_detector.pt')

_yolo_detector = None
_yolo_mtime = 0.0


def get_yolo_detector():
    """Nạp mô hình YOLOv8 đã train và tự động cập nhật khi file .pt thay đổi."""
    global _yolo_detector, _yolo_mtime
    if os.path.exists(YOLO_MODEL_PATH):
        current_mtime = os.path.getmtime(YOLO_MODEL_PATH)
        if _yolo_detector is None or _yolo_detector is False or current_mtime != _yolo_mtime:
            try:
                from ultralytics import YOLO
                _yolo_detector = YOLO(YOLO_MODEL_PATH)
                _yolo_mtime = current_mtime
            except Exception:
                logger.exception("Không load được YOLO")
                _yolo_detector = False
    return _yolo_detector


def _rotate_bound(img, angle_deg):
    """Xoay ảnh giữ nguyên nội dung, dùng nền sáng trung vị của biển để không tạo viền đen giả."""
    if abs(angle_deg) < 0.8:
        return img
    h, w = img.shape[:2]
    rad = np.radians(abs(angle_deg))
    bound_w = int(w * np.cos(rad) + h * np.sin(rad))
    bound_h = int(w * np.sin(rad) + h * np.cos(rad))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    M[0, 2] += (bound_w - w) / 2.0
    M[1, 2] += (bound_h - h) / 2.0
    border_color = tuple(int(x) for x in np.median(img.reshape(-1, 3), axis=0))
    return cv2.warpAffine(
        img, M, (bound_w, bound_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_color
    )


def _trim_plate_background(plate_bgr):
    """Co sát vào vùng nền biển số để loại bỏ nẹp crom/vỏ xe thừa phía trên và dưới."""
    h, w = plate_bgr.shape[:2]
    if h < 25 or w < 40:
        return plate_bgr
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(otsu, connectivity=8)
    best_rect = None
    max_area = 0
    for i in range(1, num_l):
        bx, by, bw, bh, area = stats[i]
        if area > max_area and bw > 0.45 * w and bh > 0.30 * h:
            max_area = area
            best_rect = (bx, by, bw, bh)

    if best_rect is not None and max_area > 0.22 * (w * h):
        bx, by, bw, bh = best_rect
        pad_x = max(2, int(bw * 0.02))
        pad_y = max(2, int(bh * 0.03))
        x1 = max(0, bx - pad_x)
        y1 = max(0, by - pad_y)
        x2 = min(w, bx + bw + pad_x)
        y2 = min(h, by + bh + pad_y)
        if (x2 - x1) >= 0.5 * w and (y2 - y1) >= 0.35 * h:
            return plate_bgr[y1:y2, x1:x2]
    return plate_bgr


def deskew_plate(plate_bgr):
    """Xoay thẳng biển số 1 dòng và 2 dòng (hỗ trợ góc nghiêng tới +-65 độ)."""
    h, w = plate_bgr.shape[:2]
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 21, 6
    )
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)

    char_blobs = []
    for i in range(1, num_labels):
        bx, by, bw, bh, area = stats[i]
        if bx <= 2 or by <= 2 or (bx + bw) >= w - 2 or (by + bh) >= h - 2:
            continue
        ar = bw / float(bh + 1e-5)
        if 0.15 < ar < 1.5 and 0.14 < (bh / float(h)) < 0.82 and area > 22:
            char_blobs.append((centroids[i][0], centroids[i][1], bw, bh))

    pair_angles = []
    if len(char_blobs) >= 3:
        char_blobs = sorted(char_blobs, key=lambda c: c[0])
        for i in range(len(char_blobs)):
            cx1, cy1, bw1, bh1 = char_blobs[i]
            for j in range(i + 1, len(char_blobs)):
                cx2, cy2, bw2, bh2 = char_blobs[j]
                if 0.70 <= (bh1 / float(bh2 + 1e-5)) <= 1.42:
                    dist = np.hypot(cx2 - cx1, cy2 - cy1)
                    mean_h = 0.5 * (bh1 + bh2)
                    if 0.25 * mean_h < dist < 1.55 * mean_h:
                        dx = cx2 - cx1
                        dy = cy2 - cy1
                        if dx < 0:
                            dx, dy = -dx, -dy
                        ang = np.degrees(np.arctan2(dy, dx))
                        if abs(ang) <= 25.0:
                            pair_angles.append(ang)

    angle = 0.0
    if len(pair_angles) >= 2:
        angle = float(np.median(pair_angles))

    if abs(angle) > 1.2:
        plate_bgr = _rotate_bound(plate_bgr, angle)

    return _trim_plate_background(plate_bgr)

def rectify_plate_boundary(plate_bgr):
    """Thử tìm 4 góc biển và làm thẳng ảnh."""
    if plate_bgr is None or plate_bgr.size == 0:
        return plate_bgr

    h, w = plate_bgr.shape[:2]

    if h < 20 or w < 20:
        return plate_bgr

    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    image_area = float(w * h)
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < image_area * 0.30 or area > image_area * 0.98:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        candidates.append((area, approx.reshape(4, 2)))

    if not candidates:
        return plate_bgr

    _, points = max(candidates, key=lambda item: item[0])
    points = points.astype("float32")

    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)

    indices = [
        np.argmin(sums),   # trên trái
        np.argmin(diffs),  # trên phải
        np.argmax(sums),   # dưới phải
        np.argmax(diffs)   # dưới trái
    ]

    if len(set(indices)) != 4:
        return plate_bgr

    ordered = points[indices]
    top_left, top_right, bottom_right, bottom_left = ordered

    new_w = int(max(
        np.linalg.norm(top_right - top_left),
        np.linalg.norm(bottom_right - bottom_left)
    ))
    new_h = int(max(
        np.linalg.norm(bottom_left - top_left),
        np.linalg.norm(bottom_right - top_right)
    ))

    if new_w < 20 or new_h < 20:
        return plate_bgr

    ratio = new_w / float(new_h)
    if not 0.5 <= ratio <= 5.5:
        return plate_bgr

    destination = np.array([
        [0, 0],
        [new_w - 1, 0],
        [new_w - 1, new_h - 1],
        [0, new_h - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(ordered, destination)

    rectified = cv2.warpPerspective(
        plate_bgr,
        matrix,
        (new_w, new_h)
    )

    logger.info("Đã thử làm thẳng biển theo 4 góc.")
    return rectified

def enhance_blurry_plate(plate_bgr):
    """Khử nghiêng, cân bằng sáng khử bóng đổ nắp cốp và làm nét ký tự."""
    plate_bgr = rectify_plate_boundary(plate_bgr)
    deskewed = deskew_plate(plate_bgr)
    h_d, w_d = deskewed.shape[:2]
    aspect = w_d / float(h_d + 1e-5)

    target_w = 500 if aspect > 2.2 else 440
    target_h = max(int(target_w / aspect), 125)
    upscaled = cv2.resize(deskewed, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)

    bg_illum = cv2.GaussianBlur(gray, (0, 0), sigmaX=28.0)
    norm_gray = cv2.divide(gray, bg_illum, scale=220.0)

    blur_score = cv2.Laplacian(norm_gray, cv2.CV_64F).var()
    denoised = cv2.bilateralFilter(norm_gray, d=5, sigmaColor=35, sigmaSpace=35)

    alpha = 1.35 if blur_score < 160 else 0.65
    gaussian = cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.8)
    sharpened = cv2.addWeighted(denoised, 1.0 + alpha, gaussian, -alpha, 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(sharpened)
    return upscaled, enhanced_gray, float(blur_score)


def canonical_char_pad(bin_img, target_size=IMG_SIZE, pad_pixels=4):
    """Đưa ký tự về chính giữa khung vuông 28x28."""
    _, clean = cv2.threshold(bin_img, 100, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(clean)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        clean = clean[y:y+h, x:x+w]

    h, w = clean.shape[:2]
    max_dim = max(h, w) + 2 * pad_pixels
    square = np.zeros((max_dim, max_dim), dtype=np.uint8)
    y_off = (max_dim - h) // 2
    x_off = (max_dim - w) // 2
    square[y_off:y_off + h, x_off:x_off + w] = clean

    resized = cv2.resize(square, (target_size, target_size), interpolation=cv2.INTER_AREA)
    _, resized = cv2.threshold(resized, 90, 255, cv2.THRESH_BINARY)
    return resized


def find_2d_character_clusters(enhanced_gray, return_all_clusters=False):
    """Tìm cụm ký tự và lọc viền khung biển số ở 2 mép trái/phải."""
    h_img, w_img = enhanced_gray.shape[:2]
    blurred = cv2.GaussianBlur(enhanced_gray, (3, 3), 0)

    block_sz = max(35, int(min(h_img, w_img) * 0.16) | 1)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_sz, 8
    )

    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    raw_boxes = []

    margin_x = max(2, int(w_img * 0.008))
    margin_y = max(2, int(h_img * 0.012))

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        ar = w / float(h + 1e-5)
        h_ratio = h / float(h_img)
        extent = area / float(w * h + 1e-5)

        if x <= margin_x or y <= margin_y or (x + w) >= (w_img - margin_x) or (y + h) >= (h_img - margin_y):
            continue

        if ar < 0.22 and (x < w_img * 0.02 or (x + w) > w_img * 0.98):
            continue

        if (0.14 < ar < 0.98) and (0.18 < h_ratio < 0.84) and (area > 75) and (0.18 < extent < 0.95):
            raw_boxes.append((x, y, w, h))

    if not raw_boxes:
        return [], thresh

    used = set()
    all_clusters = []
    raw_boxes = sorted(raw_boxes, key=lambda b: b[0])

    for idx_r, ref in enumerate(raw_boxes):
        if idx_r in used:
            continue
        rx, ry, rw, rh = ref
        rcx, rcy = rx + rw / 2.0, ry + rh / 2.0
        cluster, cluster_indices = [], []
        for idx_b, b in enumerate(raw_boxes):
            bx, by, bw, bh = b
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            if (0.68 * rh <= bh <= 1.38 * rh) and (abs(bcx - rcx) < 11.5 * rh) and (abs(bcy - rcy) < 2.5 * rh):
                cluster.append(b)
                cluster_indices.append(idx_b)

        clean_cluster = []
        for i, (x1, y1, w1, h1) in enumerate(cluster):
            is_inner = False
            for j, (x2, y2, w2, h2) in enumerate(cluster):
                if i != j and x1 >= x2 - 2 and y1 >= y2 - 2 and (x1 + w1) <= (x2 + w2 + 2) and (y1 + h1) <= (y2 + h2 + 2):
                    is_inner = True
                    break
            if not is_inner:
                clean_cluster.append((x1, y1, w1, h1))

        if len(clean_cluster) >= 4:
            med_h = float(np.median([b[3] for b in clean_cluster]))
            med_w = float(np.median([b[2] for b in clean_cluster]))
            filtered = []
            for (bx, by, bw, bh) in clean_cluster:
                if 0.75 * med_h <= bh <= 1.25 * med_h:
                    if (bx < w_img * 0.08 or (bx + bw) > w_img * 0.92) and (bw < 0.15 * med_w):
                        continue
                    filtered.append((bx, by, bw, bh))

            if len(filtered) >= 4:
                all_clusters.append(filtered)
                for ci in cluster_indices:
                    used.add(ci)

    if return_all_clusters:
        return all_clusters, thresh
    if not all_clusters:
        return [], thresh
    return max(all_clusters, key=len), thresh


def is_real_plate_region(crop_bgr):
    """Loại bỏ đèn phanh đỏ đơn sắc hoặc vùng nhiễu không có tương phản chữ."""
    if crop_bgr is None or crop_bgr.size == 0:
        return False
    b, g, r = cv2.split(crop_bgr)
    if np.mean(r) > np.mean(g) * 1.60 and np.mean(r) > np.mean(b) * 1.60:
        return False
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray)) > 14.0

_yolo_model_moi = None


def get_yolo_model_moi():
    global _yolo_model_moi

    if _yolo_model_moi is None:
        from ultralytics import YOLO

        model_path = os.path.join(
            os.path.dirname(BASE_DIR),
            "models",
            "yolo_plate_detector_new.pt"
        )

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Không tìm thấy model mới: {model_path}")

        _yolo_model_moi = YOLO(model_path)
        logger.info("Đã tải model YOLO mới: %s", model_path)

    return _yolo_model_moi

def detect_all_plates(vehicle_bgr, conf_thresh=0.30):
    """Sử dụng trực tiếp khung bounding box chuẩn xác từ mô hình YOLOv8 đã train."""
    h_img, w_img = vehicle_bgr.shape[:2]
    candidate_boxes = []

    # Chạy cả model cũ và model mới trên cùng ảnh
    model_cu = get_yolo_detector()
    model_moi = get_yolo_model_moi()

    if not model_cu:
        raise RuntimeError("Không tải được model YOLO cũ.")

    for yolo_model in (model_cu, model_moi):
        results = yolo_model.predict(
            vehicle_bgr,
            imgsz=1280,
            conf=conf_thresh,
            iou=0.45,
            verbose=False
        )

        if not results or results[0].boxes is None:
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()

        for box, conf in zip(boxes, confs):
            x1, y1, x2, y2 = map(int, box)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w_img, x2)
            y2 = min(h_img, y2)

            bw = x2 - x1
            bh = y2 - y1

            if bw <= 0 or bh <= 0:
                continue

            ar = bw / float(bh)

            if bw >= 20 and bh >= 12 and 0.50 <= ar <= 5.5:
                crop_cand = vehicle_bgr[y1:y2, x1:x2]

                if is_real_plate_region(crop_cand):
                    candidate_boxes.append(
                        (x1, y1, bw, bh, float(conf))
                    )

    # Loại những khung chồng lặp giữa hai model
    if candidate_boxes:
        nms_boxes = [
            [x, y, w, h]
            for x, y, w, h, conf in candidate_boxes
        ]
        nms_scores = [
            float(conf)
            for x, y, w, h, conf in candidate_boxes
        ]

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            nms_scores,
            score_threshold=conf_thresh,
            nms_threshold=0.45
        )

        if len(indices) > 0:
            indices = np.asarray(indices).flatten()
            candidate_boxes = [
                candidate_boxes[int(i)] for i in indices
            ]
        else:
            candidate_boxes = []

    candidate_boxes = sorted(candidate_boxes, key=lambda b: b[0])

    detected_plates = []
    for (x, y, w, h, conf) in candidate_boxes:
        detected_plates.append({
            'crop': vehicle_bgr[y:y+h, x:x+w],
            'bbox': (x, y, w, h),
            'conf': conf
        })

    if not detected_plates:
        logger.info("Không phát hiện được biển số hợp lệ trong ảnh.")

    return detected_plates


def detect_and_crop_plate_opencv(vehicle_bgr):
    plates = detect_all_plates(vehicle_bgr)
    return plates[0]['crop'], plates[0]['bbox']


def _sort_two_row_plate_candidates(candidates, plate_aspect_ratio=2.0):
    """Phân biệt và gắn nhãn dòng (row=0 cho 1 dòng; row=1,2 cho 2 dòng)."""
    if len(candidates) <= 1:
        return candidates

    centers = np.array(
        [[c['box'][0] + c['box'][2] / 2.0, c['box'][1] + c['box'][3] / 2.0] for c in candidates],
        dtype=np.float32
    )
    mean_h = float(np.mean([c['box'][3] for c in candidates]))
    y_span = float(np.max(centers[:, 1]) - np.min(centers[:, 1]))

    # Biển 1 dòng
    if plate_aspect_ratio > 2.35 or y_span <= 0.70 * mean_h:
        sorted_1d = sorted(candidates, key=lambda item: item['box'][0])
        for c in sorted_1d:
            c['row'] = 0
        if len(sorted_1d) > 8:
            med_w = float(np.median([c['box'][2] for c in sorted_1d]))
            while len(sorted_1d) > 8:
                left_w = sorted_1d[0]['box'][2]
                right_w = sorted_1d[-1]['box'][2]
                if right_w <= left_w and right_w < 0.75 * med_w:
                    sorted_1d.pop(-1)
                elif left_w < 0.75 * med_w:
                    sorted_1d.pop(0)
                else:
                    sorted_1d.pop(-1)
        return sorted_1d

    # Biển 2 dòng
    slopes = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dx = centers[j, 0] - centers[i, 0]
            dy = centers[j, 1] - centers[i, 1]
            if abs(dx) > 0.25 * mean_h and abs(dy) < 0.70 * mean_h:
                slopes.append(dy / dx)

    slope = float(np.median(slopes)) if slopes else 0.0
    mean_x = float(np.mean(centers[:, 0]))

    proj_y = [
        (c['box'][1] + c['box'][3] / 2.0) - slope * ((c['box'][0] + c['box'][2] / 2.0) - mean_x)
        for c in candidates
    ]
    mid_proj_y = 0.5 * (max(proj_y) + min(proj_y))

    top_row = sorted([c for c, py in zip(candidates, proj_y) if py < mid_proj_y], key=lambda item: item['box'][0])
    bottom_row = sorted([c for c, py in zip(candidates, proj_y) if py >= mid_proj_y], key=lambda item: item['box'][0])

    for c in top_row:
        c['row'] = 1
    for c in bottom_row:
        c['row'] = 2

    sorted_all = top_row + bottom_row
    if len(sorted_all) > 9:
        sorted_all = sorted(sorted_all, key=lambda c: c['box'][2] * c['box'][3], reverse=True)[:9]
        return _sort_two_row_plate_candidates(sorted_all, plate_aspect_ratio)

    return sorted_all


def segment_characters(plate_bgr):
    plate_resized, enhanced_gray, blur_score = enhance_blurry_plate(plate_bgr)
    boxes, thresh_vis = find_2d_character_clusters(enhanced_gray, return_all_clusters=False)

    candidates = []
    vis_img = plate_resized.copy()
    h_p, w_p = plate_resized.shape[:2]
    plate_ar = w_p / float(h_p + 1e-5)

    for (x, y, w, h) in boxes:
        roi_gray = enhanced_gray[y:y+h, x:x+w]
        roi_blur = cv2.GaussianBlur(roi_gray, (3, 3), 0)
        _, char_solid = cv2.threshold(roi_blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

        n_lbl, lbls, st, _ = cv2.connectedComponentsWithStats(char_solid, connectivity=8)
        if n_lbl > 1:
            areas = st[1:, cv2.CC_STAT_AREA]
            keep = [i + 1 for i, a in enumerate(areas) if a >= 0.25 * areas.max()]
            clean_char = (np.isin(lbls, keep) * 255).astype(np.uint8)
        else:
            clean_char = char_solid

        char_norm = canonical_char_pad(clean_char, IMG_SIZE, pad_pixels=4)
        candidates.append({
            'box': (x, y, w, h),
            'aspect_ratio': w / float(h + 1e-5),
            'blur_score': blur_score,
            'img': char_norm
        })

    candidates = _sort_two_row_plate_candidates(candidates, plate_aspect_ratio=plate_ar)

    for c in candidates:
        x, y, w, h = c['box']
        cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return candidates, thresh_vis, vis_img


def post_process_vn_plate(raw_chars, candidates=None):
    """
    Hậu xử lý và định dạng chuẩn theo số ký tự từng dòng:
    - 7 ký tự (29 999-XE)               -> XX XXX-XX
    - 8 ký tự (4 trên + 4 dưới)         -> XX-XX XXXX   (VD: 67-L3 8888, 66-H9 6666, 50-RA 7777)
    - 8 ký tự (3 trên + 5 dưới / 1 dòng)-> XXX-XXX.XX   (VD: 63E-000.06, 15A-285.72)
    - 9 ký tự (4 trên + 5 dưới)         -> XX-XX XXX.XX (VD: 29-AB 388.88, 59-F1 939.39)
    """
    letter_to_digit = {
        'B': '8', 'D': '0', 'O': '0', 'Q': '0',
        'S': '5', 'Z': '2', 'G': '6', 'T': '1',
        'I': '1', 'L': '1', 'A': '4', 'F': '5'
    }
    digit_to_letter = {
        '8': 'B', '0': 'D', '5': 'S', '2': 'Z',
        '6': 'G', '4': 'A', '1': 'T', '7': 'F'
    }

    corrected = list(raw_chars)
    n = len(corrected)
    top_count = sum(1 for c in (candidates or []) if c.get('row') == 1)
    bot_count = sum(1 for c in (candidates or []) if c.get('row') == 2)

    # 1. Biển 7 ký tự (29 999-XE, 29 999-PL)
    if n == 7:
        for i in range(n):
            ar = candidates[i]['aspect_ratio'] if (candidates and i < len(candidates)) else 0.50
            if i < 5:
                if ar < 0.36 and corrected[i] in ['4', 'A', 'T', 'I', 'L', '7']:
                    corrected[i] = '1'
                elif corrected[i] in letter_to_digit:
                    corrected[i] = letter_to_digit[corrected[i]]
            else:
                if corrected[i] in digit_to_letter:
                    corrected[i] = digit_to_letter[corrected[i]]
        res = "".join(corrected)
        return f"{res[:2]} {res[2:5]}-{res[5:]}"

    # 2. Biển 8 ký tự xe máy 4 số (4 ký tự trên + 4 số dưới: 67-L3 8888, 66-H9 6666, 50-RA 7777)
    if n == 8 and top_count == 4 and bot_count == 4:
        for i in range(n):
            ar = candidates[i]['aspect_ratio'] if (candidates and i < len(candidates)) else 0.50
            if i == 2:
                if corrected[i] in digit_to_letter:
                    corrected[i] = digit_to_letter[corrected[i]]
            elif i == 3:
                # Vị trí thứ 4 có thể là SỐ (L3, H9, M7) hoặc CHỮ (RA, FD) -> giữ nguyên dự đoán CNN
                pass
            else:
                if ar < 0.36 and corrected[i] in ['4', 'A', 'T', 'I', 'L', '7']:
                    corrected[i] = '1'
                elif corrected[i] in letter_to_digit:
                    corrected[i] = letter_to_digit[corrected[i]]
        res = "".join(corrected)
        return f"{res[:2]}-{res[2:4]} {res[4:]}"

    # 3. Biển 8 ký tự ô tô (63E-000.06, 15A-285.72) hoặc 9 ký tự xe máy (29-AB 388.88, 59-F1 939.39)
    for i, ch in enumerate(corrected):
        ar = candidates[i]['aspect_ratio'] if (candidates and i < len(candidates)) else 0.50
        if i == 2:
            if ch in digit_to_letter:
                corrected[i] = digit_to_letter[ch]
        elif i == 3 and n == 9:
            pass
        elif i in [0, 1] or i >= 4 or (i == 3 and n == 8):
            if ar < 0.36 and ch in ['4', 'A', 'T', 'I', 'L', '7']:
                corrected[i] = '1'
            elif ch in letter_to_digit:
                corrected[i] = letter_to_digit[ch]

    res = "".join(corrected)
    if len(res) == 8:
        return f"{res[:3]}-{res[3:6]}.{res[6:]}"
    elif len(res) == 9:
        return f"{res[:2]}-{res[2:4]} {res[4:7]}.{res[7:]}"
    return res
