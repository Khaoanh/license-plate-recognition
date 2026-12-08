# Lưu ý

- Mỗi thay đổi đều phải đi kèm với một Git commit tương ứng để thuận tiện cho việc theo dõi và hoàn tác (rollback) sau này.
- Sau bất kỳ thay đổi nào, bạn phải viết mới hoặc cập nhật các bài kiểm thử (test) liên quan, đồng thời đảm bảo rằng tất cả các bài kiểm thử và quy trình xác minh đều đạt yêu cầu trước khi bàn giao công việc cho người dùng.

## Kiểm thử và xác minh

Dự án này vừa có code vừa có model học sâu, nên "test" được chia làm hai loại với yêu cầu khác nhau.

### 1. Thay đổi code

Áp dụng cho API, tiền xử lý ảnh, hậu xử lý chuỗi, truy cập DB, giao diện.

- Viết hoặc cập nhật unit test (pytest) cho phần thay đổi, kèm test cho các trường hợp biên.
- Toàn bộ test phải pass trước khi commit.
- Test phải chạy được khi không có model thật: dùng stub/fixture cho YOLO và CNN, không phụ thuộc file model hay GPU.

### 2. Thay đổi model hoặc cấu hình tiền xử lý

Áp dụng cho kiến trúc CNN, tham số augment, hyperparameter, và mọi thay đổi trong file config tiền xử lý OpenCV.

- Không bắt buộc unit test. Thay vào đó **bắt buộc báo cáo metric**: chạy `evaluate.py` trên tập test đóng băng và ghi kết quả vào `reports/` (định dạng có thể so sánh giữa các lần chạy).
- Báo cáo tối thiểu gồm: plate exact-match, CER, segment pass rate, và kết quả riêng cho biển 1 dòng / 2 dòng / xe máy / tập ảnh khó.
- Commit phải tham chiếu tới báo cáo đó. Không có báo cáo thì không coi là hoàn thành.
- Thay đổi cấu hình tiền xử lý phải bump version config. Crop train cũ giữ nguyên version cũ; không trộn crop của hai version trong cùng một lần train.

### 3. Định nghĩa "đạt"

- Code: test pass, không hồi quy.
- Model: metric không thấp hơn ngưỡng nghiệm thu trong `docs/product-design.md`; nếu thấp hơn, phải nêu rõ lý do trong commit message và không được tuyên bố hoàn thành.

### 4. Không được làm

- Không commit file model nặng, dataset, hay ảnh người dùng.
- Không dùng tập test để chỉnh tham số (leak). Tập test chỉ dùng để báo cáo.
- Không gộp thay đổi model và refactor code lớn trong cùng một commit, vì sẽ không đọc được metric tương ứng.
