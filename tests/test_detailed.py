import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main


class CNN:
    def predict(self, x, verbose=0):
        assert x.shape[1:] == (28, 28, 1)
        return np.tile([0.2, 0.8], (len(x), 1))


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "load_models", lambda: (CNN(), {"0": "0", "1": "A"}))
    monkeypatch.setattr(main.preprocess, "detect_all_plates", lambda img: [])
    with TestClient(main.app) as client:
        yield client


def image_bytes(fmt="PNG", size=(20, 20)):
    output = io.BytesIO()
    Image.new("RGB", size, (80, 120, 160)).save(output, format=fmt)
    return output.getvalue()


def post(client, data, name="image.webp"):
    return client.post("/api/predict-detail", files={"file": (name, data, "image/webp")})


@pytest.mark.parametrize("fmt", ["WEBP", "PNG", "JPEG"])
def test_valid_images_and_fallback(client, fmt):
    response = post(client, image_bytes(fmt))
    assert response.status_code == 200
    assert response.json()["total_plates"] == 0
    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200


def test_results_and_actual_crops(client, monkeypatch):
    crop1 = np.full((12, 24, 3), 80, np.uint8)
    crop2 = np.full((14, 28, 3), 180, np.uint8)
    plates = [{"crop": c, "bbox": (i, 2, c.shape[1], c.shape[0]), "conf": 0.8}
              for i, c in enumerate([crop1, crop2, crop1])]
    monkeypatch.setattr(main.preprocess, "detect_all_plates", lambda img: plates)
    calls = []
    def segment(crop):
        calls.append(crop)
        count = 3 if len(calls) == 3 else 4
        return ([{"img": np.full((28, 28), i * 50, np.uint8)} for i in range(count)], np.zeros(crop.shape[:2], dtype=np.uint8), crop.copy())
    monkeypatch.setattr(main.preprocess, "segment_characters", segment)
    monkeypatch.setattr(main.preprocess, "post_process_vn_plate", lambda raw, cands: "corrected")
    result = post(client, image_bytes("WEBP")).json()
    assert result["total_plates"] == 2
    assert result["annotated_image_base64"].startswith("data:image/jpeg;base64,")
    for plate, original in zip(result["plates"], [crop1, crop2]):
        assert plate["plate_text"] == "corrected (?)"
        assert plate["confidence"] == 80.0
        prefix, data = plate["crop_image_base64"].split(",")
        assert prefix == "data:image/jpeg;base64"
        decoded = np.array(Image.open(io.BytesIO(base64.b64decode(data))))
        assert decoded.shape == original.shape
        assert abs(float(decoded.mean()) - float(original.mean())) < 3
        assert [c["character"] for c in plate["characters"]] == ["A"] * 4
        for i, char in enumerate(plate["characters"]):
            assert char["confidence"] == 80.0
            prefix, data = char["image_base64"].split(",")
            assert prefix == "data:image/png;base64"
            assert np.array(Image.open(io.BytesIO(base64.b64decode(data)))).mean() == i * 50


def test_invalid_missing_and_limits(client, monkeypatch):
    assert client.post("/api/predict-detail").status_code == 400
    assert client.post("/api/predict-detail", files={"other": ("x", b"x")}).status_code == 422
    assert post(client, b"RIFF\x00\x00\x00\x00WEBPbroken").status_code == 400
    assert post(client, image_bytes("WEBP")[:20]).status_code == 400
    assert post(client, b"x" * (main.MAX_BYTES + 1)).status_code == 413
    assert post(client, b"x" * (main.MAX_REQUEST_BYTES + 1)).status_code == 413
    # Real compressed WebP with dimensions over the pixel limit, rejected before OpenCV decode.
    big = image_bytes("WEBP", (5000, 4001))
    monkeypatch.setattr(main.cv2, "imdecode", lambda *args: pytest.fail("decoded oversized image"))
    assert post(client, big).status_code == 413


def test_error_does_not_expose_or_log_user_data(client, monkeypatch, caplog):
    def fail(img):
        raise ValueError("secret plate and image")
    monkeypatch.setattr(main.preprocess, "detect_all_plates", fail)
    response = post(client, image_bytes())
    assert response.status_code == 500
    assert "secret" not in response.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize("count", [4, 5, 6, 7, 10])
def test_both_endpoints_share_results(client, monkeypatch, count):
    monkeypatch.setattr(main.preprocess, "detect_all_plates", lambda img: [
        {"crop": img, "bbox": (0, 0, 20, 20), "conf": 0.9} for _ in range(2)])
    monkeypatch.setattr(main.preprocess, "segment_characters", lambda img: (
        [{"img": np.zeros((28, 28), dtype=np.uint8)} for _ in range(count)],
        np.zeros(img.shape[:2], dtype=np.uint8), img.copy()))
    monkeypatch.setattr(main.preprocess, "post_process_vn_plate", lambda raw, cands: ''.join(raw))
    files = {"file": ("image.png", image_bytes(), "image/png")}
    standard = client.post("/api/predict", files=files).json()
    detail = client.post("/api/predict-detail", files=files).json()
    assert standard["total_plates"] == detail["total_plates"] == 2
    for basic, expanded in zip(standard["plates"], detail["plates"]):
        assert basic["plate_text"] == 'A' * count + (' (?)' if count < 7 else '')
        assert basic == {key: expanded[key] for key in basic}
        assert set(basic) == {"plate_text", "confidence", "bbox"}
        assert len(expanded["characters"]) == count
        assert "crop_image_base64" in expanded
    assert standard["annotated_image_base64"] == detail["annotated_image_base64"]
