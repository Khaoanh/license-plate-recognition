# Web thực nghiệm nhận diện biển số

Ứng dụng trình diễn cục bộ sử dụng YOLO, OpenCV và CNN từ `ALPR_FastAPI.zip`. Kết quả chỉ mang tính thực nghiệm, cần kiểm tra lại; không dùng làm căn cứ xử phạt hay kiểm soát ra vào. Điểm hiển thị là trung bình độ tin cậy ký tự, không phải xác suất toàn biển số đúng.

## Chuẩn bị và chạy

1. Dùng Python 3.11 và tạo môi trường ảo: `python -m venv .venv`, sau đó kích hoạt môi trường.
2. Cài phụ thuộc: `python -m pip install -r requirements.txt`. TensorFlow và Ultralytics cần môi trường tương thích; thời gian cài đặt và bộ nhớ phụ thuộc máy.
3. Giải nén riêng ba tệp `fastapi_model/yolo_plate_detector.pt`, `fastapi_model/best_char_cnn.keras`, `fastapi_model/class_indices.json` trong `ALPR_FastAPI.zip` vào thư mục cục bộ `models/`. Không đưa model, dữ liệu hoặc ảnh người dùng vào Git. Có thể đặt biến môi trường `ALPR_MODEL_DIR` hoặc các biến `ALPR_YOLO_PATH`, `ALPR_CNN_PATH`, `ALPR_CLASS_MAP_PATH` để chọn đường dẫn khác.
4. Trên Windows, chạy `.\chay` trong PowerShell tại thư mục dự án, rồi mở `http://127.0.0.1:8000/`. Lệnh tương đương là `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Nếu model hoặc thư viện không tải được, ứng dụng sẽ không khởi động thành công. Nếu server cũ đang chạy, dừng nó trước khi chạy lệnh mới.

Ảnh JPG, PNG hoặc WebP được hỗ trợ, giới hạn 10 MiB và 20 triệu pixel; giới hạn pixel là lựa chọn ban đầu, cần xác minh trên máy demo. Ảnh ký tự và nhãn CNN thô có thể khác kết quả biển sau hậu xử lý. Không cung cấp ứng dụng trực tiếp ra Internet: cấu hình này chưa có xác thực, TLS hay kiểm soát tài nguyên cho môi trường sản xuất. Timeout ở trình duyệt không đảm bảo dừng suy luận trên máy chủ.

## Kiểm thử

Chạy `python -m pytest -q`; kiểm thử giao diện cần Node.js có sẵn trong PATH. Các kiểm thử API sử dụng stub và không cần model hoặc GPU. Cần kiểm thử tích hợp riêng với model thật và ảnh được phép sử dụng, ghi môi trường và kết quả mà không đưa ảnh nhạy cảm vào Git. Chưa có ngưỡng chất lượng model được thống nhất; không suy diễn độ chính xác từ kết quả test phần mềm. Xem [thiết kế sản phẩm](docs/product-design.md) và [giải pháp kỹ thuật](docs/technical-solution.md).
