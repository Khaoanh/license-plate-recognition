# Hướng dẫn chạy và kiểm tra bản trình diễn

Ứng dụng nhận ảnh phương tiện và hiển thị kết quả thử nghiệm. Kết quả cần được kiểm tra lại; không sử dụng làm căn cứ xử phạt hoặc kiểm soát ra vào. Hướng dẫn này dành cho Windows, chạy cục bộ.

## 1. Chuẩn bị

- Python 3.11, Node.js (chỉ cần khi chạy test giao diện) và đủ dung lượng cài TensorFlow/Ultralytics. `requirements.txt` có một số phụ thuộc chỉ đặt phiên bản tối thiểu nên cài mới có thể khác môi trường đã kiểm tra.
- Ba tệp model cục bộ, đặt **trực tiếp** trong `models/`:

```text
models/
  yolo_plate_detector.pt
  best_char_cnn.keras
  class_indices.json
```

Nếu có `ALPR_FastAPI.zip`, ba tệp nguồn nằm trong thư mục `fastapi_model/` của ZIP. Đưa model qua kênh riêng phù hợp; không commit trọng số, ZIP, dataset hay ảnh người dùng. Có thể đặt `ALPR_MODEL_DIR`, hoặc `ALPR_YOLO_PATH`, `ALPR_CNN_PATH`, `ALPR_CLASS_MAP_PATH` để chỉ định đường dẫn khác.

Tại PowerShell trong thư mục dự án, tạo môi trường và cài phụ thuộc:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Chạy ứng dụng

Dùng trực tiếp Python trong môi trường ảo (không cần kích hoạt):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.detailed:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000/`. Nếu đã kích hoạt môi trường ảo bằng `.\.venv\Scripts\Activate.ps1`, có thể chạy `.\chay`. Tệp `chay.cmd` dùng lệnh `python` đang có trong PATH; nếu chưa kích hoạt, nó có thể dùng Python hệ thống. Dừng server bằng `Ctrl+C`; nếu cổng 8000 đang dùng, dừng tiến trình cũ hoặc chọn cổng khác với `--port`.

Ảnh đầu vào hỗ trợ JPG, PNG và WebP, tối đa 10 MiB và 20 triệu pixel. `GET /api/health` trả trạng thái sau khi model đã nạp; lỗi model hoặc phụ thuộc có thể ngăn server khởi động. Giới hạn pixel và hiệu năng cần kiểm tra trên máy trình diễn. Đây không phải cấu hình triển khai công khai.

**Quyền riêng tư của phiên bản hiện tại:** mã API đang ghi ảnh crop/ảnh debug vào `debug_bien_so/` và in ký tự dự đoán ra đầu ra tiến trình; trang có thể lưu lịch sử trong trình duyệt. Không dùng ảnh nhạy cảm khi chưa được phép, không đưa các dữ liệu này vào Git và bảo vệ máy/log. Hành vi này khác yêu cầu không lưu ảnh mặc định trong tài liệu thiết kế; cần xử lý riêng trước khi coi là đáp ứng yêu cầu đó.

## 3. Dữ liệu VNLP và đánh giá

Đặt hoặc trỏ đến dữ liệu đánh giá với cấu trúc ví dụ (đường dẫn không bắt buộc cố định):

```text
D:\data\detection\
  one_row\
  two_rows\
  two_rows_label_xe_may\
```

Script xử lý một thư mục trực tiếp mỗi lần. Nhãn và tọa độ được đọc từ tên ảnh; `evaluate_vnlp.py` hiện tạm hiểu bốn số cuối là `x1,y1,x2,y2`, trong khi README gốc của VNLP ghi `x,y,width,height`. Cần xem các ảnh kiểm tra nhãn và xác nhận trước khi diễn giải metric. Mỗi ảnh được giả định chỉ có một nhãn biển; biển khác chưa gán nhãn có thể bị tính FP. Chưa xác minh VNLP có trùng dữ liệu huấn luyện hay không.

Chạy 100 ảnh một dòng, seed cố định:

```powershell
.\.venv\Scripts\python.exe evaluate_vnlp.py D:\data\detection\one_row --limit 100 --seed 202612 --manifest reports\local\one-selection.json --json reports\local\one-metrics.json --csv reports\local\one-details.csv
```

Đổi thư mục và tên tệp đầu ra cho `two_rows` hoặc `two_rows_label_xe_may`. Chạy lại cùng danh sách đã chọn bằng manifest (không dùng `--limit`):

```powershell
.\.venv\Scripts\python.exe evaluate_vnlp.py D:\data\detection\one_row --manifest-in reports\local\one-selection.json --manifest reports\local\one-replay-selection.json --json reports\local\one-replay-metrics.json --csv reports\local\one-replay-details.csv
```

Script ghi đè các tệp đầu ra đã có: chọn đường dẫn mới để giữ kết quả cũ. Manifest lưu tên tệp chứ không băm nội dung; phải giữ nguyên dữ liệu, model, mã và thư viện để so sánh có ý nghĩa. Nếu phép đo thất bại, không dùng số liệu cũ như kết quả lượt chạy mới.

**Tái lập kết quả đã lưu:** báo cáo 300 ảnh được tạo bằng Python hệ thống 3.11.0, OpenCV 4.13.0.92, Pillow 12.2.0, NumPy 2.4.6, TensorFlow 2.22.0 và Ultralytics 8.4.230. Khi kiểm tra lại bằng `.venv` có OpenCV 5.1.0.95 và Pillow 13.0.0, cùng danh sách ảnh và box phát hiện nhưng một số dự đoán chữ ở hai nhóm hai dòng khác báo cáo gốc. Chạy lại cả ba nhóm bằng môi trường hệ thống có phiên bản như báo cáo gốc thì kết quả khớp từng dòng. Sự khác biệt phiên bản là khả năng cần kiểm tra, chưa chứng minh là nguyên nhân. Kiểm tra `reports/local/vnlp-original-300/moi-truong.json` và đối chiếu phiên bản trên máy nộp; không cam kết cài mới sẽ tái lập chính xác.

Ví dụ chạy lại manifest một dòng bằng đúng Python hệ thống đã kiểm tra trên máy này (đường dẫn Python và dữ liệu có thể khác trên máy khác):

```powershell
& 'C:\Program Files\Python311\python.exe' evaluate_vnlp.py D:\data\detection\one_row --manifest-in reports\local\vnlp-original-300\one_row-manifest.json --manifest reports\local\kiem-tra-lai\one-manifest.json --json reports\local\kiem-tra-lai\one-metrics.json --csv reports\local\kiem-tra-lai\one-details.csv
```

Chỉ số phát hiện: TP là box có IoU lớn nhất đạt từ 0,5, FP là các box thừa, FN là nhãn không được ghép. Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Script xuất Precision/Recall và các số đếm; bảng tổng hợp 300 ảnh tính thêm F1 từ các số đếm đó. Nhãn và dự đoán được chuyển chữ hoa, bỏ ký tự ngoài A–Z và 0–9. Character Accuracy = 1 − tổng khoảng cách Levenshtein / tổng số ký tự nhãn trên các biển phát hiện đúng; Exact Match toàn hệ thống tính cả biển bỏ sót là sai. Mẫu số bằng 0 được ghi `null`.

Kết quả kiểm tra 300 ảnh trên máy này nằm tại `reports/local/vnlp-original-300/`, gồm `bao-cao.md`, `tong-hop.csv`, manifest/CSV từng nhóm và ảnh để người xem kiểm tra bbox. Thư mục `reports/local/` bị Git bỏ qua và chứa dữ liệu có thể nhạy cảm; không tự đưa vào gói công khai. Tài liệu `docs/vnlp-evaluation.md` trong bản làm việc có thêm thông tin nếu được cung cấp cùng dự án.

## 4. Kiểm thử và lưu ý khi nộp

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Các test API dùng stub cho model và không yêu cầu GPU hay trọng số thật; test giao diện cần Node.js trong PATH. Nếu giữ các test thử nghiệm cục bộ dưới `reports/local/`, một số test ở đó còn yêu cầu manifest và dữ liệu VNLP tại đường dẫn gốc. Việc test phần mềm thành công không chứng minh độ chính xác model; cần kiểm tra ảnh/nhãn và điều kiện dữ liệu trước khi trình bày kết quả.

**Kiểm tra gói nộp:** một số tệp cần chạy trong bản làm việc hiện tại, gồm `app/detailed.py`, `evaluate_vnlp.py` và `chay.cmd`, đang chưa được Git theo dõi tại thời điểm kiểm tra. Model, dữ liệu và manifest trong `reports/local/` cũng không thuộc Git. Nếu nộp từ Git hoặc `git archive`, cần kiểm tra những gì thực sự có trong gói và chuẩn bị các phụ thuộc ngoài Git qua kênh được phép; không giả định chúng tự đi kèm. Không nộp ảnh, biển số hoặc dữ liệu nhạy cảm khi chưa có quyền.
