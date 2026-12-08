import base64
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from fastapi.staticfiles import StaticFiles

from . import preprocess

MAX_BYTES = 10 * 1024 * 1024
# Multipart headers and fields have a bounded allowance beyond the file limit.
MAX_REQUEST_BYTES = MAX_BYTES + 1024 * 1024
MAX_PIXELS = 20_000_000
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
logger = logging.getLogger(__name__)


def load_models():
    # All three paths may be configured independently; no weights are loaded at import.
    model_dir = Path(os.environ.get("ALPR_MODEL_DIR", "models"))
    cnn_path = os.environ.get("ALPR_CNN_PATH", str(model_dir / "best_char_cnn.keras"))
    map_path = os.environ.get("ALPR_CLASS_MAP_PATH", str(model_dir / "class_indices.json"))
    yolo_path = os.environ.get("ALPR_YOLO_PATH", str(model_dir / "yolo_plate_detector.pt"))
    import tensorflow as tf

    with open(map_path, encoding="utf-8") as f:
        class_map = json.load(f)
    cnn = tf.keras.models.load_model(cnn_path)
    preprocess.YOLO_MODEL_PATH = yolo_path
    preprocess._yolo_detector = None
    preprocess._yolo_mtime = 0.0
    if not preprocess.get_yolo_detector():
        raise RuntimeError("Unable to load YOLO model")
    return cnn, class_map


@asynccontextmanager
async def lifespan(app):
    app.state.cnn, app.state.class_map = await run_in_threadpool(load_models)
    yield


class MemoryMultiPartParser(MultiPartParser):
    # Starlette <=0.40 uses max_file_size; newer versions use spool_max_size.
    max_file_size = MAX_REQUEST_BYTES
    spool_max_size = MAX_REQUEST_BYTES


class LimitRequestBody:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        lengths = [v for k, v in scope["headers"] if k.lower() == b"content-length"]
        if len(lengths) == 1 and lengths[0].isdigit() and int(lengths[0]) > MAX_REQUEST_BYTES:
            return await JSONResponse({"detail": "Request vượt giới hạn."}, status_code=413)(scope, receive, send)
        chunks = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                return await JSONResponse({"detail": "Request vượt giới hạn."}, status_code=413)(scope, receive, send)
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        del chunks
        async def replay():
            nonlocal body
            if body is not None:
                data, body = body, None
                return {"type": "http.request", "body": data, "more_body": False}
            return await receive()
        await self.app(scope, replay, send)

app = FastAPI(title="Vietnamese ALPR API", version="1.0.0", lifespan=lifespan)
app.add_middleware(LimitRequestBody)


@app.get("/api/health")
def health():
    return {"status": "ok", "message": "ALPR FastAPI Server is running"}


@app.get("/")
def index():
    index_file = WEB_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return health()


def decode_image(contents):
    try:
        with Image.open(io.BytesIO(contents), formats=("JPEG", "PNG")) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("Invalid dimensions")
            if width * height > MAX_PIXELS:
                raise HTTPException(status_code=413, detail="Ảnh vượt giới hạn pixel.")
            image.verify()
        img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Decode failed")
        return img
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Ảnh vượt giới hạn pixel.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, cv2.error):
        raise HTTPException(status_code=400, detail="File tải lên không phải ảnh JPG/PNG hợp lệ.")


def infer(img, cnn_model, class_map):
    scene = img.copy()
    plates_result = []
    for p in preprocess.detect_all_plates(img):
        cands, _, _ = preprocess.segment_characters(p["crop"])
        if not (6 <= len(cands) <= 9):
            continue
        crops = [c["img"] for c in cands]
        x = np.expand_dims(np.array(crops, dtype="float32") / 255.0, -1)
        probs = cnn_model.predict(x, verbose=0)
        raw_chars = [class_map[str(int(i))] for i in probs.argmax(axis=1)]
        plate_text = preprocess.post_process_vn_plate(raw_chars, cands)
        conf_score = round(float(probs.max(axis=1).mean()) * 100, 2)
        bx, by, bw, bh = p["bbox"]
        cv2.rectangle(scene, (bx, by), (bx + bw, by + bh), (0, 255, 0), 3)
        cv2.putText(scene, plate_text, (bx, max(28, by - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        plates_result.append({"plate_text": plate_text, "confidence": conf_score,
                              "bbox": {"x": bx, "y": by, "w": bw, "h": bh}})
    ok, buffer = cv2.imencode(".jpg", scene)
    if not ok:
        raise RuntimeError("Image encoding failed")
    annotated_b64 = base64.b64encode(buffer).decode("utf-8")
    return {"total_plates": len(plates_result), "plates": plates_result,
            "annotated_image_base64": f"data:image/jpeg;base64,{annotated_b64}"}


@app.post("/api/predict", openapi_extra={"requestBody": {"required": True, "content": {
    "multipart/form-data": {"schema": {"type": "object", "required": ["file"],
                                         "properties": {"file": {"type": "string", "format": "binary"}}}}
}}})
async def predict_license_plate(request: Request):
    form = None
    try:
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
            raise HTTPException(status_code=400, detail="Cần multipart/form-data.")
        try:
            form = await MemoryMultiPartParser(request.headers, request.stream()).parse()
        except MultiPartException:
            raise HTTPException(status_code=400, detail="Multipart không hợp lệ.")
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(status_code=422, detail="Thiếu file.")
        contents = await file.read(MAX_BYTES + 1)
        if len(contents) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="File vượt giới hạn 10 MB.")
        img = await run_in_threadpool(decode_image, contents)
        return await run_in_threadpool(infer, img, app.state.cnn, app.state.class_map)
    except HTTPException:
        raise
    except Exception:
        logger.error("ALPR processing failed")
        raise HTTPException(status_code=500, detail="Lỗi xử lý ảnh.")
    finally:
        if form is not None:
            await form.close()


# Mounted last so API routes take precedence. The directory may be deployed later.
app.mount("/", StaticFiles(directory=str(WEB_DIR), check_dir=False), name="web")
