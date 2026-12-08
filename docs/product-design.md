# Thiết kế sản phẩm: Web thực nghiệm nhận diện biển số xe

**Trạng thái:** Đề xuất MVP, chưa triển khai và chưa đo hiệu năng.
**Tài liệu liên quan:** [Giải pháp kỹ thuật](technical-solution.md).

## 1. Bối cảnh và mục tiêu

Đồ án xây dựng hệ thống nhận diện biển số xe tự động, sử dụng YOLO để xác định vị trí biển số, xử lý ảnh OpenCV và CNN để phân loại ký tự. Sản phẩm MVP là một trang web cho phép tải ảnh phương tiện và xem kết quả nhận diện, phục vụ thực nghiệm và trình diễn đồ án.

Mục tiêu là giúp người xem thử mô hình sẵn có và quan sát kết quả nhanh, không đặt mục tiêu thay thế con người hoặc sử dụng làm căn cứ xử phạt, kiểm soát ra vào thực tế.

## 2. Người dùng và tình huống sử dụng

- **Sinh viên thực hiện đồ án:** thử ảnh và quan sát kết quả để đánh giá định tính.
- **Giảng viên/người xem:** tải một ảnh và kiểm tra kết quả trong buổi trình diễn.
- **Tình huống chính:** người dùng chọn ảnh chứa một hoặc nhiều phương tiện, gửi xử lý rồi xem ảnh đánh dấu và danh sách kết quả.

## 3. Phạm vi MVP

### Trong phạm vi

- Chọn hoặc kéo thả một ảnh JPG/PNG; xem trước và thay ảnh trước khi gửi.
- Gửi ảnh để nhận diện, hiển thị trạng thái đang xử lý và ngăn gửi lặp.
- Hiển thị ảnh đầu ra có đánh dấu và danh sách các biển số nhận dạng được; hỗ trợ nhiều kết quả nếu API trả về.
- Hiển thị điểm tin cậy ký tự trung bình như thông tin tham khảo, không coi là xác suất toàn bộ biển số đúng.
- Hiển thị thông báo khi không nhận dạng được, ảnh không hợp lệ, vượt giới hạn hoặc dịch vụ gặp lỗi; cho phép thử lại.
- Giao diện dùng được trên màn hình máy tính và điện thoại; có nhãn dễ hiểu cho nút và vùng chọn ảnh.

### Ngoài phạm vi

Đăng nhập, tài khoản, cơ sở dữ liệu, lịch sử, quản lý bãi xe, camera/video trực tiếp, xử lý hàng loạt, chỉnh sửa kết quả, xuất báo cáo và trang hoặc mục giới thiệu pipeline. Không mặc định lưu ảnh người dùng. Xem crop hoặc từng ký tự là phần mở rộng, không phải điều kiện hoàn thành MVP.

## 4. Luồng sử dụng và giao diện

Một trang duy nhất gồm tiêu đề, vùng chọn/xem trước ảnh, nút **Nhận diện** và vùng kết quả. Trên màn hình rộng đặt vùng ảnh và kết quả cạnh nhau; trên màn hình hẹp xếp theo chiều dọc.

1. Mở trang; nút nhận diện chưa khả dụng khi chưa có ảnh.
2. Chọn hoặc kéo thả ảnh; giao diện kiểm tra sơ bộ loại/dung lượng và hiển thị ảnh xem trước.
3. Nhấn **Nhận diện**; hiển thị trạng thái xử lý, không cho gửi lặp.
4. Khi thành công, hiển thị ảnh đánh dấu, số kết quả và từng biển số cùng điểm tin cậy ký tự trung bình.
5. Người dùng có thể chọn ảnh khác và thực hiện lại; kết quả cũ không được gây nhầm với ảnh mới.

### Trạng thái hiển thị

| Trạng thái | Cách thể hiện |
|---|---|
| Chưa chọn ảnh | Hướng dẫn chọn ảnh, nút nhận diện bị khóa. |
| Đã chọn ảnh | Xem trước ảnh, cho phép thay ảnh và gửi. |
| Đang xử lý | Thông báo đang xử lý; vô hiệu hóa thao tác gửi lặp. |
| Có kết quả | Ảnh đánh dấu và danh sách tất cả kết quả API trả về. |
| Không nhận dạng được | Thông báo không nhận dạng được; gợi ý thử ảnh rõ hơn. Không khẳng định ảnh chắc chắn không có biển số. |
| Lỗi | Nêu loại lỗi phù hợp, cho phép chọn ảnh khác hoặc thử lại. |

Đề xuất giới hạn ban đầu: JPG/PNG, tối đa 10 MB mỗi ảnh; đây là yêu cầu triển khai, cần xác minh trên máy demo. Kết quả được gắn nhãn **thực nghiệm, cần kiểm tra lại**.

## 5. Yêu cầu phi chức năng

- Giao diện tiếng Việt, dễ sử dụng với chuột, cảm ứng và bàn phím; thông báo lỗi có chữ, không dựa riêng vào màu sắc.
- Không yêu cầu đăng nhập hoặc kết nối đến dịch vụ suy luận bên ngoài khi trình diễn cục bộ.
- Không lưu ảnh và kết quả trên máy chủ theo mặc định; tránh ghi nội dung ảnh hoặc biển số vào log. Có thể tạm xử lý trong bộ nhớ.
- Có chỉ báo xử lý; tốc độ phụ thuộc máy, kích thước ảnh và model. Chưa cam kết thời gian phản hồi khi chưa đo.
- Không hiển thị điểm tin cậy như bảo đảm tính chính xác, và không tuyên bố hỗ trợ mọi loại biển hoặc điều kiện chụp.

## 6. Tiêu chí nghiệm thu MVP

- Người dùng có thể chọn/kéo thả một ảnh hợp lệ, xem trước, gửi và nhận kết quả trên trình duyệt.
- Với phản hồi có một hoặc nhiều kết quả, giao diện hiển thị đủ danh sách và ảnh đánh dấu do API trả về; nhãn điểm tin cậy thể hiện đúng ý nghĩa.
- Các trạng thái ảnh lỗi, quá 10 MB, không nhận dạng được và máy chủ lỗi được xử lý rõ ràng; người dùng có thể thử lại.
- Giao diện dùng được ở kích thước máy tính và điện thoại; không có mục giới thiệu pipeline.
- Các kiểm thử phần mềm liên quan đạt; có buổi kiểm thử tích hợp bằng model thật và ghi lại môi trường, ảnh thử phù hợp và kết quả.

### Nghiệm thu chất lượng model

Ngưỡng định lượng **chưa được nhóm/giảng viên thống nhất**, vì chưa có phép đo baseline đáng tin cậy. Trước khi nghiệm thu model hoặc triển khai thay đổi model/tiền xử lý, nhóm phải thống nhất và ghi lại các ngưỡng plate exact-match, CER và segment pass rate, bao gồm các nhóm biển một dòng, hai dòng, xe máy và ảnh khó. Không mặc định coi model đạt khi chưa có ngưỡng và báo cáo. Định nghĩa, quy trình đo và giới hạn tập test xem tài liệu kỹ thuật.

## 7. Hướng phát triển sau MVP

Sau khi đánh giá phiên bản ảnh tĩnh, có thể cân nhắc xem từng bước tách ký tự, lịch sử có sự đồng ý, xử lý video hoặc camera. Các chức năng này cần thiết kế và đánh giá riêng về hiệu năng, bảo mật và quyền riêng tư.
