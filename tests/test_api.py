import base64
import io
import sys

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from app import main


class CNN:
    def predict(self, x, verbose=0):
        assert x.shape[1:] == (28, 28, 1)
        return np.tile([[0.9, 0.1]], (len(x), 1))


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "load_models", lambda: (CNN(), {"0": "1", "1": "A"}))
    with TestClient(main.app) as client:
        yield client


def image_bytes(fmt="PNG", size=(20, 20)):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format=fmt)
    return buf.getvalue()


def post(client, data):
    return client.post("/api/predict", files={"file": ("fake.jpg", data, "image/jpeg")})


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_results(client, monkeypatch, fmt, count):
    monkeypatch.setattr(main.preprocess, "detect_all_plates", lambda img: [
        {"crop": img, "bbox": (1, 2, 10, 11), "conf": 0.9} for _ in range(count)])
    monkeypatch.setattr(main.preprocess, "segment_characters", lambda crop: (
        [{"img": np.zeros((28, 28), dtype=np.uint8), "aspect_ratio": 0.5} for _ in range(8)],
        np.zeros(crop.shape[:2], dtype=np.uint8), crop.copy()))
    response = post(client, image_bytes(fmt))
    assert response.status_code == 200
    result = response.json()
    assert result["total_plates"] == count
    assert len(result["plates"]) == count
    if count:
        assert result["plates"][0] == {"plate_text": "11T-111.11", "confidence": 90.0,
                                          "bbox": {"x": 1, "y": 2, "w": 10, "h": 11}}
    assert base64.b64decode(result["annotated_image_base64"].split(",")[1]).startswith(b"\xff\xd8")


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n", image_bytes("BMP")])
def test_invalid(client, data):
    assert post(client, data).status_code == 400


def test_limits_before_decode(client, monkeypatch):
    monkeypatch.setattr(main.cv2, "imdecode", lambda *a: pytest.fail("decoded oversized image"))
    assert post(client, b"x" * (main.MAX_BYTES + 1)).status_code == 413
    monkeypatch.setattr(main, "MAX_PIXELS", 399)
    assert post(client, image_bytes()).status_code == 413


def test_processing_error(client, monkeypatch):
    def fail(img):
        raise RuntimeError("secret")
    monkeypatch.setattr(main.preprocess, "detect_all_plates", fail)
    response = post(client, image_bytes())
    assert response.status_code == 500
    assert "secret" not in response.text


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_short_candidates_skipped(client, monkeypatch, count):
    monkeypatch.setattr(main.preprocess, "detect_all_plates", lambda img: [{"crop": img, "bbox": (0, 0, 20, 20), "conf": 0.9}])
    monkeypatch.setattr(main.preprocess, "segment_characters", lambda img: ([{}] * count, np.zeros(img.shape[:2], dtype=np.uint8), img.copy()))
    assert post(client, image_bytes()).json()["total_plates"] == 0


@pytest.mark.parametrize("count", [4, 5, 6, 7, 10])
def test_current_candidate_threshold(client, monkeypatch, count):
    monkeypatch.setattr(main.preprocess, "detect_all_plates", lambda img: [{"crop": img, "bbox": (0, 0, 20, 20), "conf": 0.9}])
    monkeypatch.setattr(main.preprocess, "segment_characters", lambda img: ([{"img": np.zeros((28, 28), dtype=np.uint8)}] * count, np.zeros(img.shape[:2], dtype=np.uint8), img.copy()))
    monkeypatch.setattr(main.preprocess, "post_process_vn_plate", lambda chars, candidates: ''.join(chars))
    result = post(client, image_bytes()).json()
    assert result["total_plates"] == 1
    assert result["plates"][0]["plate_text"] == '1' * count + (' (?)' if count < 7 else '')
    assert set(result) == {"total_plates", "plates", "annotated_image_base64"}
    assert set(result["plates"][0]) == {"plate_text", "confidence", "bbox"}
    assert post(client, image_bytes("WEBP")).status_code == 400


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_import_does_not_load_tensorflow():
    # The runtime may have imported TensorFlow for other tests; inspect in a fresh interpreter.
    import subprocess
    subprocess.run([sys.executable, "-c", "import sys; import app.main; assert 'tensorflow' not in sys.modules and 'ultralytics' not in sys.modules"], check=True)


@pytest.mark.parametrize("size", [1024 * 1024 + 1, 10 * 1024 * 1024])
def test_valid_large_file_never_rolls_to_disk(client, monkeypatch, size):
    import tempfile
    def no_rollover(self):
        pytest.fail("multipart file rolled to disk")
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", no_rollover)
    monkeypatch.setattr(main.preprocess, "detect_all_plates", lambda img: [])
    image = image_bytes()
    response = post(client, image + b"\0" * (size - len(image)))
    assert response.status_code == 200


def test_total_request_limit_with_and_without_content_length(monkeypatch):
    import asyncio
    called = []
    async def inner(scope, receive, send):
        called.append(True)
    middleware = main.LimitRequestBody(inner)
    async def run(headers, chunks):
        sent = []
        iterator = iter(chunks)
        async def receive():
            return next(iterator)
        async def send(message):
            sent.append(message)
        await middleware({"type": "http", "headers": headers}, receive, send)
        return sent
    chunks = [{"type": "http.request", "body": b"x" * main.MAX_REQUEST_BYTES, "more_body": True},
              {"type": "http.request", "body": b"x", "more_body": False}]
    for headers in ([], [(b"content-length", b"1")],
                    [(b"content-length", str(main.MAX_REQUEST_BYTES + 1).encode())]):
        sent = asyncio.run(run(headers, chunks))
        assert sent[0]["status"] == 413
    assert not called


def test_multipart_errors_and_request_overhead(client):
    response = client.post("/api/predict", content=b"x" * (main.MAX_REQUEST_BYTES + 1),
                           headers={"content-type": "multipart/form-data; boundary=x"})
    assert response.status_code == 413
    assert client.post("/api/predict", content=b"", headers={"content-type": "multipart/form-data"}).status_code == 400
    assert client.post("/api/predict", files={"other": ("x", b"x")}).status_code == 422
