# Chuẩn bị train thử YOLO trên Colab

Tài liệu này chuẩn bị quy trình, **không phải xác nhận dữ liệu đã đủ điều kiện và không tự chạy training**. Model hiện tại được giữ nguyên; chưa có checkpoint mới hay kết quả so sánh mới.

## 1. Những việc cần xác nhận trước

- Xác minh quyền sử dụng/chia sẻ ảnh và model, đặc biệt trước khi tải dữ liệu lên Colab. Kiểm tra điều kiện license của model và thư viện.
- Rà soát quy ước tọa độ VNLP: README nguồn ghi `xywh`, trong khi công cụ cũ tạm dùng `xyxy`. Trên máy hiện tại, `reports/local/vnlp-coordinate-review/` có 9 ảnh gốc và hai cách vẽ; xem `HUONG-DAN.md` và điền `review.csv`. Mẫu lấy từ train/validation dự thảo, không lấy từ test. Chín mẫu không chứng minh toàn bộ nhãn đúng.
- Giữ 60 bản ghi cách ly ngoài train thử, không tự xóa nhãn. Dữ liệu đối chiếu đang ở `reports/local/yolo-conflict-review/`; bảng cần người duyệt nằm tại `reports/local/yolo-training-prep/`.
- Duyệt từng ảnh train/validation được chọn: tất cả biển thuộc phạm vi đều có box bao trọn, tọa độ đúng ảnh. Nhóm cùng xe/cảnh và ảnh gần trùng; kiểm tra giao nhau giữa các tập. VNLP chưa được xác minh độc lập với dữ liệu đã train model cũ.
- Test dự kiến hiện **chưa được phê duyệt hay đóng băng**. Giữ riêng, không đưa ảnh test vào train/validation hoặc dùng để chọn tham số. Cần duyệt manifest/hash, phương pháp tách và ngưỡng nghiệm thu trước phép đo cuối.

`reports/local/` chứa ảnh, tên tệp và thông tin biển số nhạy cảm; không đưa vào Git. Các thư mục dữ liệu/model cục bộ và các tệp chưa được Git theo dõi cần được chuẩn bị riêng nếu chuyển sang máy khác.

## 2. Mẫu annotation để điền sau khi đã kiểm tra

`reports/local/yolo-training-prep/annotations-pending-template.csv` là mẫu 33.712 dòng cho train/validation dự thảo. Mỗi dòng chỉ có đường dẫn, hash, kích thước; `boxes_xyxy` là `[]` và ba trường xác nhận đều `false`. **Đây chưa phải nhãn được duyệt**. Không đổi các cờ thành `true` hàng loạt: người duyệt phải xác nhận từng ảnh, và phải ghi đủ mọi box biển bằng pixel `[x1,y1,x2,y2]` theo đúng quy tắc đã kiểm tra. Giữ bản mẫu gốc và lưu bản đã duyệt dưới tên khác.

Công cụ `prepare_yolo_trainval.py` cần CSV annotation có các cột:

```text
relative_path,sha256,width,height,boxes_xyxy,location_confirmed,all_plates_confirmed,bbox_rule_confirmed
```

Ba trường xác nhận phải là `true` cho **từng ảnh được đưa vào train/validation**. `boxes_xyxy` là mảng JSON gồm mọi biển, ví dụ `[[10,5,90,45],[110,6,190,46]]`; khi lưu CSV, các dấu phẩy trong JSON phải được quote theo chuẩn CSV. Không dựa vào ô `bbox_filename` để tự sinh nhãn. Nếu chỉ dùng tập con đã duyệt để thử, tạo train/val manifest tập con tương ứng và chỉ cung cấp các dòng annotation của chúng; vẫn đối chiếu manifest test và quarantine đầy đủ. Không dùng ảnh/ngữ cảnh test để chọn tập con.

Ví dụ chỉ chạy **sau khi có file annotation đã được duyệt**, thay tên đường dẫn cho phù hợp:

```powershell
python prepare_yolo_trainval.py --dataset-root 'D:\data\detection' --annotations 'reports\local\annotations-reviewed.csv' --output 'reports\local\yolo-approved-trainval'
```

Mặc định công cụ kiểm tra bốn manifest dự thảo trong `reports/local/vnlp-draft-split-v2/`. Nó đối chiếu path, nhóm, chuỗi biển và hash giữa train/validation/test/quarantine; chỉ đọc metadata test/quarantine, không đọc hay sao chép ảnh của hai nhóm đó. Nó từ chối thiếu xác nhận, ảnh đổi hash, kích thước/box sai, đường dẫn không an toàn và thư mục output đã tồn tại. Nếu cần chọn tập con, dùng các tùy chọn `--train`, `--val` và đối chiếu `--test`, `--quarantine` với metadata được duyệt; xem `python prepare_yolo_trainval.py --help`.

Sau khi mọi kiểm tra thành công, output là bản sao train/val riêng, gồm `train/images`, `train/labels`, `val/images`, `val/labels`, manifest, audit và YAML không có test. Công cụ không thể chứng minh ảnh gần trùng, cùng xe/cảnh hoặc việc người duyệt đã nhìn đúng; những việc đó vẫn cần con người và nguồn dữ liệu xác minh. Bảo vệ output vì tên và ảnh có thể nhạy cảm.

## 3. Notebook Colab

Mở `notebooks/yolo_finetune_trial.ipynb` trong Colab **sau khi dữ liệu và quyền đã được duyệt**. Tự chuẩn bị bản sao model gốc và bản sao train/val đã duyệt ở hai đường dẫn riêng; không upload ảnh test. Đọc từng cell và chỉnh các đường dẫn. Mặc định `APPROVED=False` và `CONTINUE_FULL_TRAINING=False`; notebook phải dừng cho đến khi người dùng tự xác nhận.

Notebook kiểm tra GPU CUDA, hash model cũ, manifest/hash của tập train/val được công cụ tạo, phân tách giữa train/val và output riêng. Lượt đầu chạy một epoch để đo thời gian và kiểm tra; chỉ sau khi lượt đó hoàn tất, có checkpoint, xem thời gian và người dùng bật xác nhận riêng mới chạy train dài. Lượt dài bắt đầu lại từ model cũ và tạo thư mục candidate riêng, không ghi đè checkpoint cũ. Quota Colab có thể thay đổi; không có ước lượng thời gian đáng tin cậy trước benchmark. Checkpoint trong `/content` có thể mất khi runtime kết thúc; tải qua kênh phù hợp về đường dẫn mới, không đưa model vào Git.

Bản backup cục bộ của model cũ có SHA-256 `f8ae58e25eb38e3d9953de5c289d492ccd4c636b26d5a49d98955a7607c9403b` trong `models/backups/`. Nó cùng ổ đĩa với bản gốc; nếu được phép, giữ thêm bản sao an toàn ở nơi khác.

## 4. Sau khi train — chưa thay model app

Đóng băng model/param, rồi so sánh model cũ và model mới trên cùng test phù hợp đã duyệt, dùng cùng nhãn, CNN, code, thư viện và manifest/hash. Không dùng test chọn checkpoint hay chỉnh tham số. Quy trình dự án yêu cầu `evaluate.py`, plate exact-match, CER, segment pass rate và phân nhóm một dòng, hai dòng, xe máy, ảnh khó; ngưỡng nghiệm thu chưa được thống nhất và `evaluate.py` chưa có. Cần chuẩn bị công cụ/nhãn còn thiếu và báo cáo trước khi tuyên bố đạt. `evaluate_vnlp.py` hiện có một phần metric nhưng chưa đủ segment pass rate và giả định một GT/ảnh. Chỉ sau khi có báo cáo và quyết định của bạn mới cân nhắc chạy app với `ALPR_YOLO_PATH` trỏ đến model mới; không ghi đè model cũ.
