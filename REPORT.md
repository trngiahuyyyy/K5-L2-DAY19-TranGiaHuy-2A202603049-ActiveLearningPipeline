# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho baseline và cả 3 vòng `round0`, `round1`, `round2`; huấn luyện 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh cố định (đã chốt SHA-256 trước khi chạy baseline và train), gồm tổng cộng **95 box**: `car`: **74**, `truck`: **10**, `pedestrian`: **11**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python tools/al.py init --seed 49` để lấy ngẫu nhiên có phân tầng 20 ảnh trải đều qua toàn bộ 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`: mỗi đoạn 3 ảnh; `R10`: 2 ảnh), đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập huấn luyện ban đầu bao phủ nhiều bối cảnh ánh sáng và làn đường khác nhau, tránh bị lặp khung hình gần giống nhau ngay từ vòng đầu. Tổng nhãn vòng 0: `car`: 46, `truck`: 6, `pedestrian`: 1.
- **Quy ước tôi tự thêm khi gán nhãn:** Không thêm quy ước trái với [docs/GUIDELINE.md](docs/GUIDELINE.md); áp dụng nhất quán cho cả bộ test và các vòng train, đặc biệt xử lý chặt các tình huống biên như bỏ hẳn rơ-moóc khung lưới che xe kéo (không gán `truck`), chỉ ôm phần nhìn thấy khi xe tải bị xe khác che phía dưới, giữ ngưỡng chiều cao box tối thiểu 16 px và bỏ người đang ngồi trên yên xe đạp.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.869 | 0.847 | 0.874 | 0.860 | 0.927 | 0.886 | 0.794 |
| round0 | 20 | 0.811 | 0.859 | 0.832 | 0.845 | 0.931 | 0.782 | 0.720 |
| round1 | 35 | 0.819 | 0.830 | 0.821 | 0.825 | 0.930 | 0.735 | 0.793 |
| round2 | 50 | 0.856 | 0.832 | 0.884 | 0.857 | 0.938 | 0.900 | 0.731 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 57 / 5 / 3 / 8 / 6 | `d19_153.jpg` (độ bất định 0,9434): phía phải ngã tư có nhiều phương tiện chồng lấp sát nhau (`pedestrian` đứng gần cột đèn, nhiều `car` và một `truck` phía sau bị che một phần) khiến model phân vân khi tách từng vật và dễ nhầm ranh giới `car`/`truck`. Ngoài ra ở `d19_091.jpg`, model dự đoán trùng cả hai box `car` và `truck` chồng khít (IoU > 0,90) lên cùng một xe lớn sát mép phải. |
| round2 | 15 / 15 | 23 / 8 / 2 / 4 / 7 | `d19_249.jpg` (độ bất định 0,7786): chiếc xe tải thùng trắng lớn bên phải đang mở toang cửa hậu để lộ thùng hàng khiến model bỏ sót hoàn toàn (hình dạng khác xe tải đóng kín thông thường), đồng thời nhận nhầm xe phía bên trái thành `car` thay vì `truck` và phân vân quanh nhóm `pedestrian` đứng sát nhau trong vùng tối. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Ở `round0` (20 ảnh), `mAP50` giảm từ `0.869` xuống `0.811` do tập dữ liệu đầu còn nhỏ và rất thiếu mẫu lớp hiếm (chỉ 6 `truck`, 1 `pedestrian`). Qua hai vòng active learning, `mAP50` tăng đều từ `0.811` (`round0`) lên `0.819` (`round1`) và đạt `0.856` (`round2`), tiệm cận baseline (`0.869`) chỉ với 50 ảnh train, trong khi **Recall** (`0.884`) đã vượt baseline (`0.874`). Xét từng lớp ở `round2` so với baseline COCO:
  - `car`: `0.938` vs `0.927` (+0,011, vượt baseline).
  - `truck`: `0.900` vs `0.886` (+0,014, vượt baseline).
  - `pedestrian`: `0.731` vs `0.794` (-0,063, vẫn thấp hơn baseline).
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - **Cải thiện nhiều nhất qua các vòng train là `truck`:** AP50 tăng mạnh từ `0.782` (`round0`) và `0.735` (`round1`) lên **`0.900`** ở `round2` (+0,118 so với `round0`, vượt baseline `0.886`; Recall đạt `0.900`, chỉ còn `FN = 1`). Lý do là vòng 1 và vòng 2 bổ sung đúng các ca khó về `truck` bị che khuất, xe tải mở cửa hậu và các cặp xe dễ nhầm `car`/`truck` (đổi lớp 3 box ở vòng 1, 2 box ở vòng 2, và thêm các mẫu `truck` bị sót).
  - **Kém nhất là `pedestrian`:** AP50 dừng ở **`0.731`** (`TP = 6`, `FP = 1`, `FN = 5`, Recall chỉ `0.545`). Nguyên nhân chính là mất cân bằng dữ liệu rất lớn: cả 50 ảnh train chỉ có tổng cộng **10 box `pedestrian`** (`1` ở vòng 0, `5` ở vòng 1, `4` ở vòng 2) so với **136 `car`** và **17 `truck`**. Ngoài ra, người đi bộ thường mảnh, đứng trong bóng râm hoặc bị che khuất nên dễ rớt độ tin cậy; tập test cũng chỉ có 11 mẫu `pedestrian` nên chỉ biến động 1–2 box đã làm AP50 thay đổi đáng kể (`0.720 → 0.793 → 0.731`).
- **Lỗi theo ID ảnh (model `round2` trên bộ test):**
  - **Ví dụ bỏ sót (FN):** **`d19_266.jpg`** — model bỏ sót 2 `pedestrian` (một người đang cúi gập xếp hành lý vào cốp xe tại tọa độ `277,145–299,189`, một người đứng sau xe bị che một phần tại `309,139–322,180`) và bỏ sót luôn chiếc `car` màu đen đang mở cốp sau (`252,129–320,187`). *Giả thuyết:* tư thế cúi gập người khác xa dáng đứng thẳng thường gặp của `pedestrian` trong 10 mẫu train ít ỏi; nền tối dưới bóng cây làm giảm độ tương phản; nắp cốp mở dựng lên kết hợp người đứng chắn phía sau làm biến dạng hình dáng chuẩn của xe con.
  - **Ví dụ nhận nhầm (FP):** **`d19_253.jpg`** — model dự đoán nhầm một box `pedestrian` với độ tin cậy `0.553` (`439,123–466,183`) lên một người đang **ngồi đạp xe đạp màu vàng** ở sát mép phải ảnh (theo guideline, người đang ngồi trên yên xe đạp không thuộc lớp `pedestrian`). *Giả thuyết:* trọng số pretrained COCO nhận diện mọi dáng người (kể cả người đi xe đạp) là `person`, trong khi 50 ảnh train chưa có đủ mẫu phủ định (hard negative) chứa người đi xe đạp để đầu phát hiện (`freeze=23`) học cách loại trừ. *(Một dạng nhận nhầm khác là nhầm lớp giữa `car` và `truck` ở **`d19_212.jpg`**, nơi model dự đoán `car` với độ tin cậy `0.723`, IoU `0.90` lên nhãn test `truck` nhìn từ phía sau trong vùng tối).*
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** Ở vòng 0, 20 ảnh được lấy đều khắp 7 đoạn ghi (`R01`–`R03`, `R07`–`R10`, mỗi đoạn 2–3 ảnh) nên đa số là khung hình giao thông thông thường, rất ít `pedestrian` (chỉ 1 box/20 ảnh). Ngược lại, ở vòng 1 và vòng 2, cơ chế chọn theo độ bất định tập trung mạnh vào các đoạn ghi có cảnh phức tạp hơn (`R07` 5 ảnh và `R03` 4 ảnh ở vòng 1; `R08` 5 ảnh và `R02` 3 ảnh ở vòng 2): nhiều vật chồng lấp, bóng râm, tình huống dễ nhầm `car`/`truck` và đặc biệt giàu lớp hiếm hơn (mật độ `pedestrian` tăng từ 0,05 box/ảnh ở vòng 0 lên 0,30 box/ảnh ở vòng 1–2).

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi (`R04`, `R05`, `R06`):** Kích thước tập test rất nhỏ, đặc biệt `truck` chỉ có 10 box và `pedestrian` chỉ có 11 box, nên phương sai của các chỉ số rất cao — chỉ thay đổi đúng/sai 1 box đã làm Recall của lớp đó biến động gần 10% và AP50 nhảy vài phần trăm. Hơn nữa, 30 ảnh chỉ đến từ 3 đoạn ghi ban ngày với cùng góc camera hành trình nên kết quả cao trên bộ test này chưa chứng minh model sẽ tổng quát tốt sang điều kiện ban đêm, trời mưa, ngược sáng mạnh hoặc bối cảnh đường phố khác.
- **Điểm dừng và kế hoạch nếu có thêm hai giờ:** Tôi dừng ở **`round2`** vì đã hoàn thành đủ 2 vòng active learning bắt buộc, `mAP50` tăng ổn định qua cả ba lần huấn luyện (`0.811 → 0.819 → 0.856`) và cả hai lớp `car` (`0.938`), `truck` (`0.900`) đều đã vượt baseline COCO. Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp **`round3`** từ danh sách [selections/round3.txt](selections/round3.txt) đã sinh để bổ sung thêm mẫu `pedestrian` ở tư thế đa dạng (bị che, cúi người, trong bóng râm) và các ca phủ định khó (người đi xe đạp, xe buýt, rơ-moóc); (2) tách một nhánh thí nghiệm riêng để so sánh cấu hình mở khóa thêm tầng (giảm `freeze`) hoặc thử trọng số `yolo26s.pt` mà không dùng điểm test để tinh chỉnh trực tiếp.
