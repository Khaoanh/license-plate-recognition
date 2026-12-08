# Giải pháp kỹ thuật: Web thực nghiệm nhận diện biển số xe

**Trạng thái:** Đề xuất triển khai MVP; không khẳng định mã hiện có đã đáp ứng toàn bộ yêu cầu.
**Phạm vi sản phẩm:** [Thiết kế sản phẩm](product-design.md).

## 1. Hiện trạng đầu vào

Trong thư mục làm việc, `CNN.zip` và `CNN_2.zip` chứa ảnh ký tự phân theo lớp; `YOLO.zip` chứa dữ liệu phát hiện biển số. `ALPR_FastAPI.zip` gồm `main.py`, `preprocess.py`, `requirements.txt`, `fastapi_model/yolo_plate_detector.pt`, `fastapi_model/best_char_cnn.keras` và `fastapi_model/class_indices.json` (ánh xạ 31 lớp). Các ZIP và model không thuộc nội dung Git cần commit.

Mã `main.py` trong ZIP đã có `GET /` và `POST /api/predict`; tải CNN, ánh xạ lớp và khởi tạo YOLO khi khởi động. Nó trả ảnh JPEG đánh dấu dưới dạng data URL và danh sách kết quả. Đây là kết quả đọc mã, **chưa xác nhận chạy được trên môi trường đích hoặc đo chất lượng model**.

## 2. Kiến trúc MVP

```text
Trình duyệt: HTML/CSS/JavaScript
        │ POST ảnh multipart/form-data
        ▼
FastAPI ── kiểm tra đầu vào ── YOLO phát hiện vùng biển số
                                     │
                            OpenCV tăng cường/tách ký tự
                                     │
                            CNN phân loại từng ký tự
                                     │
                            Hậu xử lý ghép/định dạng
        ◄── JSON kết quả + ảnh đánh dấu ──┘
```

Đề xuất FastAPI phục vụ frontend tĩnh cùng origin để triển khai đơn giản; không cần database và không gọi API AI bên ngoài. Model được nạp một lần khi khởi động, dùng lại cho các yêu cầu. MVP tập trung một ảnh mỗi yêu cầu, không xử lý video. Xác minh hành vi đồng thời và bộ nhớ trước khi mở rộng số worker hoặc người dùng.

## 3. Hợp đồng API

### Hiện có

- `GET /`: trả trạng thái server. Do model nạp lúc khởi động, lỗi nạp model có thể khiến ứng dụng không khởi chạy; endpoint này không thay thế kiểm tra tích hợp thực tế.
- `POST /api/predict`: nhận `multipart/form-data`, trường ảnh tên `file`. Mã hiện tại trả 400 nếu OpenCV không giải mã được ảnh. Ví dụ phản hồi minh họa:

```json
{
  "total_plates": 1,
  "plates": [
    {
      "plate_text": "30A-123.45",
      "confidence": 92.4,
      "bbox": {"x": 100, "y": 80, "w": 180, "h": 60}
    }
  ],
  "annotated_image_base64": "data:image/jpeg;base64,..."
}
```

`bbox` gồm tọa độ góc trên trái và chiều rộng/cao theo pixel ảnh đầu vào. `confidence` hiện là trung bình các xác suất lớn nhất của CNN trên từng ký tự, nhân 100; không phải xác suất cả biển số đúng hoặc độ tin cậy YOLO. Sau nhận diện có hậu xử lý ký tự nên chỉ dùng làm điểm tham khảo.

Mã hiện bỏ qua ứng viên có số ký tự tách được ngoài khoảng 6–9. Vì vậy `total_plates: 0` chỉ có nghĩa là **không có kết quả được trả về**, không chứng minh ảnh không có biển số. Nhiều kết quả được hỗ trợ theo danh sách API, không đảm bảo phát hiện mọi biển trong ảnh.

### Cần bổ sung khi triển khai

- Kiểm tra định dạng ảnh JPG/PNG thực tế và kích thước dữ liệu tối đa 10 MB phía server, không chỉ dựa vào phần mở rộng hoặc MIME do client gửi; xử lý ảnh hỏng và giới hạn kích thước ảnh giải mã để giảm rủi ro cạn bộ nhớ. Chọn giới hạn pixel cụ thể sau khi thử trên máy đích.
- Quy ước lỗi dễ dùng: `400` ảnh hỏng/không hỗ trợ, `413` vượt giới hạn, `500` lỗi xử lý; không trả stack trace cho client. Thiết lập timeout phía client với thông báo thử lại, có lưu ý timeout client không đảm bảo hủy suy luận phía server.
- Giữ JSON tương thích với API hiện tại. Nếu bổ sung trường hoặc thay đổi ý nghĩa hợp đồng, phải cập nhật test và frontend tương ứng.
- Nếu phục vụ khác origin, cấu hình CORS theo danh sách origin được phép; không giữ mặc định mở rộng `*` kết hợp credentials như mã mẫu.
- Điểm sức khỏe cần phân biệt trạng thái tiến trình/model nếu muốn dùng cho giám sát; không tuyên bố sẵn sàng khi model chưa được nạp.

## 4. Tổ chức mã và dữ liệu đề xuất

```text
project/
  app/                    # FastAPI, tiền xử lý và cấu hình
  web/                    # HTML/CSS/JS
  tests/                  # pytest, fixture và stub
  docs/                   # tài liệu
  reports/                # báo cáo metric, không chứa dữ liệu nhạy cảm
  models/                 # cục bộ: .pt, .keras, class_indices.json
```

Đây là cấu trúc dự kiến, không phải cấu trúc hiện đã tồn tại. Khi triển khai cần tách mã cần thiết từ ZIP, cấu hình đường dẫn model ngoài mã nguồn và cập nhật `.gitignore` để loại model, dataset, ảnh người dùng và tệp sinh ra. Không commit ZIP, trọng số model, dataset hoặc ảnh người dùng. Phân phối model bằng kênh riêng phù hợp, ghi rõ phiên bản/checksum để tái lập; không commit dữ liệu nhạy cảm trong báo cáo.

Không thay đổi thuật toán hoặc cấu hình tiền xử lý chỉ để tích hợp giao diện. Nếu bắt buộc thay đổi, áp dụng quy trình model và version config trong `AGENTS.md`, giữ crop các phiên bản tách biệt.

## 5. Cài đặt và vận hành dự kiến

1. Chuẩn bị Python và môi trường ảo tương thích; kiểm tra phiên bản TensorFlow, OpenCV, Ultralytics và hệ điều hành. `requirements.txt` gốc có các phụ thuộc dùng ngưỡng tối thiểu, chưa đảm bảo tái lập hoàn toàn.
2. Cài phụ thuộc với phiên bản đã được nhóm xác minh, đặt model và file ánh xạ lớp tại đường dẫn cấu hình. Kiểm tra quyền truy cập, sự tương thích model/thư viện và tài nguyên RAM.
3. Khởi động Uvicorn/FastAPI, xác nhận model được tải thành công và mở frontend cùng origin.
4. Thử ảnh mẫu được phép sử dụng, kiểm tra kết quả và thời gian trên cấu hình máy demo. CPU/GPU, thời gian khởi động và suy luận thực tế cần đo; chưa có cam kết hiệu năng.
5. Khi công bố ngoài máy cục bộ, cần thiết kế riêng về TLS, xác thực, giới hạn truy cập, quản lý log và tài nguyên. Không coi cấu hình demo là sẵn sàng sản xuất.

## 6. Kiểm thử và xác minh

### Kiểm thử phần mềm

Viết/cập nhật pytest cho API và thành phần xử lý thay đổi, gồm ảnh hợp lệ, một/nhiều kết quả, không kết quả, file rỗng/hỏng, định dạng không hỗ trợ, kích thước vượt giới hạn, lỗi suy luận và hợp đồng JSON. Dùng stub/fixture cho YOLO và CNN để chạy không cần model thật hoặc GPU; test không tải model tại thời điểm import. Kiểm tra riêng luồng giao diện: chọn/thay ảnh, trạng thái xử lý, lỗi, gửi lặp và màn hình hẹp. Toàn bộ test liên quan phải đạt trước commit thay đổi code.

Chạy thêm kiểm thử tích hợp model thật bằng ảnh được phép sử dụng: kiểm tra nạp model, nhận ảnh, đường đi qua pipeline và hiển thị. Ghi phiên bản thư viện, cấu hình máy và kết quả; không đưa ảnh người dùng vào Git. Kiểm thử tích hợp không thay thế đánh giá định lượng.

### Đánh giá model và tránh rò rỉ

Đóng băng tập test có nhãn đúng, tách độc lập với train/validation theo nguồn ảnh hoặc phương tiện khi có thể; kiểm tra ảnh trùng và biến thể augmentation. Không dùng test để chỉnh ngưỡng hay hyperparameter; dùng validation cho việc đó. Lưu định danh/phiên bản tập test và phương pháp tách, không commit ảnh nhạy cảm.

Với mỗi thay đổi model hoặc cấu hình tiền xử lý, chạy `evaluate.py` trên tập test đóng băng và ghi báo cáo có thể so sánh vào `reports/`; công cụ và tập test này hiện chưa được xác nhận có sẵn trong kho và cần xây dựng/chuẩn bị trước. Báo cáo gồm:

- **Plate exact-match:** số biển dự đoán đúng toàn bộ sau quy tắc chuẩn hóa đã công bố chia số biển ground truth; định nghĩa ghép dự đoán–ground truth và tính cả trường hợp bỏ sót.
- **CER:** tổng khoảng cách chỉnh sửa ký tự chia tổng số ký tự ground truth, sau cùng quy tắc chuẩn hóa; quy định cách tính dự đoán thiếu/thừa.
- **Segment pass rate:** số biển có tập ký tự tách đạt tiêu chí đã công bố chia số biển được đưa vào đánh giá tách; công bố mẫu số, ground truth và cách xử lý biển không phát hiện.
- Các chỉ số riêng cho biển một dòng, hai dòng, xe máy, ảnh khó; ghi số mẫu mỗi nhóm, phép ghép, phiên bản model/config và thời gian đo. Các nhóm có thể giao nhau, không cộng trực tiếp mẫu số.

Ngưỡng nghiệm thu chưa được thống nhất trong [thiết kế sản phẩm](product-design.md). Không kết luận model đạt hoặc hoàn thành thay đổi model/tiền xử lý nếu thiếu ngưỡng được duyệt và báo cáo; nếu metric thấp hơn ngưỡng, nêu lý do trong commit message và không tuyên bố hoàn thành. Không trộn thay đổi model với refactor code lớn trong cùng commit.

## 7. Trình tự triển khai và rủi ro

1. Kiểm chứng môi trường và chạy pipeline ZIP với model thật, ghi baseline mà không chỉnh model.
2. Tổ chức mã, cấu hình đường dẫn model, bảo vệ dữ liệu; bổ sung API validation và test stub.
3. Tạo giao diện một trang theo thiết kế sản phẩm và test các trạng thái.
4. Kiểm thử tích hợp, đánh giá trên tập test đóng băng và chuẩn bị demo.

Rủi ro chính: lệch phiên bản thư viện/model, phân đoạn thất bại với ảnh mờ/nghiêng hoặc định dạng lạ, tài nguyên suy luận hạn chế, và rò rỉ dữ liệu giữa train/test. Không suy diễn độ chính xác hay hỗ trợ mọi loại biển từ việc API chạy thành công.
