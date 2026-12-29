# So sánh kết quả hai lần chạy theo nhãn chuẩn

**Ngày phân tích:** 01/12/2026  
**Nguồn nhãn chuẩn:** [labels.txt](./labels.txt)

## Phạm vi và cách tính

Đối chiếu 3.161 ảnh trong `labels.txt` với kết quả của hai lần chạy ngày 30/11/2026:

- **Size 960:** `20261130_195012_726357` (19:50)
- **Size 800:** `20261130_173924_778045` (17:39)

Ghép nhãn theo tên ảnh. So sánh `main_class` với nhãn chuẩn để tính độ chính xác phân loại. Tính thêm tỷ lệ ảnh mà nhãn thật xuất hiện ở bất kỳ vị trí nào trong `predicted_classes`; đây là chỉ số bao phủ nhãn, không phải độ chính xác phân loại. Tên lớp trong nhãn được quy đổi tương ứng: `glass` = Thủy tinh, `metal` = Kim loại, `paper` = Giấy, `plastic` = Nhựa.

Phân bố nhãn chuẩn:

| Lớp | Số ảnh | Tỷ lệ |
|---|---:|---:|
| Thủy tinh | 749 | 23,70% |
| Kim loại | 543 | 17,18% |
| Giấy | 901 | 28,50% |
| Nhựa | 968 | 30,62% |
| **Tổng** | **3.161** | **100%** |

## Tổng quan

| Chỉ số | Size 960 — 19:50 | Size 800 — 17:39 |
|---|---:|---:|
| Số ảnh | 3.161 | 3.161 |
| `main_class` đúng | **2.127 (67,29%)** | **2.123 (67,16%)** |
| `main_class` sai | 1.034 | 1.038 |
| Nhãn thật có mặt trong `predicted_classes` | **2.666 (84,34%)** | **2.598 (82,19%)** |
| Macro F1 | **66,12%** | **65,90%** |

`main_class` thay đổi giữa hai lần chạy ở **416/3.161 ảnh**. Kết quả phân loại đúng ở cả hai lượt cho 1.956 ảnh; chỉ đúng ở size 960 là 171 ảnh; chỉ đúng ở size 800 là 167 ảnh; cả hai lượt đều sai ở 867 ảnh. Vì vậy, size 960 có thêm ròng 4 ảnh phân loại đúng.

## Kết quả theo từng lớp

Precision là tỷ lệ dự đoán của một lớp mà đúng; recall là tỷ lệ ảnh thật thuộc lớp đó được tìm đúng. F1 là trung bình điều hòa giữa precision và recall.

| Lớp thật | Số ảnh | Size 960: đúng | Precision | Recall | F1 | Size 800: đúng | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thủy tinh | 749 | 246 | 94,25% | 32,84% | 48,71% | 233 | 93,57% | 31,11% | 46,69% |
| Kim loại | 543 | 442 | 60,14% | 81,40% | 69,17% | 463 | 58,68% | 85,27% | 69,52% |
| Giấy | 901 | 712 | 77,06% | 79,02% | 78,03% | 736 | 76,43% | 81,69% | 78,97% |
| Nhựa | 968 | 727 | 63,05% | 75,10% | 68,55% | 691 | 65,68% | 71,38% | 68,42% |

## Ma trận nhầm lẫn — Size 960

Hàng là lớp thật; cột là `main_class` dự đoán.

| Lớp thật \ Dự đoán | Thủy tinh | Kim loại | Giấy | Nhựa | Khác | Không dự đoán |
|---|---:|---:|---:|---:|---:|---:|
| Thủy tinh | **246** | 193 | 41 | 251 | 18 | 0 |
| Kim loại | 4 | **442** | 48 | 39 | 10 | 0 |
| Giấy | 2 | 24 | **712** | 136 | 26 | 1 |
| Nhựa | 9 | 76 | 123 | **727** | 31 | 2 |

## Ma trận nhầm lẫn — Size 800

| Lớp thật \ Dự đoán | Thủy tinh | Kim loại | Giấy | Nhựa | Khác | Không dự đoán |
|---|---:|---:|---:|---:|---:|---:|
| Thủy tinh | **233** | 212 | 50 | 222 | 30 | 2 |
| Kim loại | 3 | **463** | 40 | 24 | 12 | 1 |
| Giấy | 1 | 21 | **736** | 115 | 28 | 0 |
| Nhựa | 12 | 93 | 137 | **691** | 33 | 2 |

## Nhận xét

- Size 960 nhỉnh hơn nhẹ về độ chính xác tổng thể: **67,29% so với 67,16%**, tương ứng thêm 4 ảnh đúng trên toàn bộ tập.
- Tỷ lệ nhãn thật xuất hiện trong danh sách dự đoán tăng từ **82,19% lên 84,34%** ở size 960, tăng 68 ảnh.
- Size 960 có recall cao hơn với **Thủy tinh** (32,84% so với 31,11%) và **Nhựa** (75,10% so với 71,38%).
- Size 800 có recall cao hơn với **Kim loại** (85,27% so với 81,40%) và **Giấy** (81,69% so với 79,02%).
- Thủy tinh là lớp khó nhận diện nhất ở cả hai lượt. Với size 960, 251 ảnh Thủy tinh bị dự đoán thành Nhựa và 193 ảnh thành Kim loại.
- Kết quả cho thấy sự đánh đổi giữa các lớp; size 960 tốt hơn nhẹ trên tập này nhưng chưa thể kết luận là tốt hơn trong mọi trường hợp.

## Đánh giá riêng Roboflow, YOLO và Fusion

CSV chi tiết lưu một dòng cho mỗi vật thể được phát hiện. Để tính accuracy theo ảnh khi một ảnh có nhiều detection, nhóm dự đoán chính theo quy tắc của `TrashEvaluator`: lớp có nhiều detection nhất; nếu hòa, chọn lớp có confidence trung bình cao hơn.

- **Accuracy / macro F1:** dựa trên một lớp chính cho mỗi ảnh, so với nhãn chuẩn.
- **Nhãn đúng xuất hiện:** số ảnh mà ít nhất một detection của stage có lớp trùng nhãn chuẩn.
- **Tất cả detection cùng đúng:** số ảnh có detection và mọi lớp detection đều trùng nhãn chuẩn. Đây là tiêu chí nghiêm ngặt về độ thuần theo ảnh, không phải object precision.
- Confidence trung bình chỉ mang tính tham khảo; confidence giữa các nguồn chưa được hiệu chuẩn chung.

### Số lượng và chỉ số tổng quát

| Size | Stage | Detection | Ảnh có detection | Detection/ảnh | Accuracy lớp chính | Macro F1 | Có nhãn đúng trong detection | Tất cả detection cùng đúng | Confidence TB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 960 | Roboflow | 7.481 | 3.098 | 2,367 | **75,32% (2.381/3.161)** | 77,23% | 84,63% (2.675) | 54,19% (1.713) | 73,27% |
| 960 | YOLO | 12.206 | 3.129 | 3,861 | **47,26% (1.494/3.161)** | 40,98% | 61,18% (1.934) | 26,26% (830) | 35,44% |
| 960 | Fusion | 15.621 | 3.158 | 4,942 | **67,29% (2.127/3.161)** | 66,12% | 84,34% (2.666) | 32,24% (1.019) | 49,78% |
| 800 | Roboflow | 7.373 | 3.101 | 2,332 | **75,39% (2.383/3.161)** | 77,41% | 84,50% (2.671) | 54,13% (1.711) | 73,25% |
| 800 | YOLO | 9.694 | 3.128 | 3,067 | **48,88% (1.545/3.161)** | 42,60% | 60,49% (1.912) | 30,91% (977) | 39,53% |
| 800 | Fusion | 13.152 | 3.156 | 4,161 | **67,16% (2.123/3.161)** | 65,90% | 82,19% (2.598) | 34,96% (1.105) | 53,82% |

Số ảnh không có detection lần lượt là: size 960 — Roboflow 63, YOLO 32, Fusion 3; size 800 — Roboflow 60, YOLO 33, Fusion 5.

### Số detection theo lớp

Các số dưới đây là số vật thể/detection trong CSV, không phải số ảnh đúng.

| Size | Stage | Thủy tinh | Kim loại | Giấy | Nhựa | Khác |
|---:|---|---:|---:|---:|---:|---:|
| 960 | Roboflow | 810 | 1.855 | 1.945 | 2.418 | 453 |
| 960 | YOLO | 5 | 2.188 | 3.228 | 5.370 | 1.415 |
| 960 | Fusion | 614 | 3.071 | 4.029 | 6.217 | 1.690 |
| 800 | Roboflow | 812 | 1.833 | 1.920 | 2.354 | 454 |
| 800 | YOLO | 4 | 1.949 | 2.484 | 4.181 | 1.076 |
| 800 | Fusion | 583 | 2.873 | 3.326 | 5.016 | 1.354 |

### Precision, recall và F1 theo lớp chính

Các chỉ số này được tính ở mức **ảnh**, dựa trên lớp chính của từng stage.

| Size | Stage | Lớp | Precision | Recall | F1 |
|---:|---|---|---:|---:|---:|
| 960 | Roboflow | Thủy tinh | 90,04% | 56,74% | 69,62% |
| 960 | Roboflow | Kim loại | 84,36% | 80,48% | 82,38% |
| 960 | Roboflow | Giấy | 77,78% | 88,57% | 82,82% |
| 960 | Roboflow | Nhựa | 73,72% | 74,48% | 74,10% |
| 960 | YOLO | Thủy tinh | 0% | 0% | 0% |
| 960 | YOLO | Kim loại | 35,49% | 69,61% | 47,01% |
| 960 | YOLO | Giấy | 66,85% | 67,15% | 67,00% |
| 960 | YOLO | Nhựa | 47,31% | 52,79% | 49,90% |
| 960 | Fusion | Thủy tinh | 94,25% | 32,84% | 48,71% |
| 960 | Fusion | Kim loại | 60,14% | 81,40% | 69,17% |
| 960 | Fusion | Giấy | 77,06% | 79,02% | 78,03% |
| 960 | Fusion | Nhựa | 63,05% | 75,10% | 68,55% |
| 800 | Roboflow | Thủy tinh | 89,96% | 57,41% | 70,09% |
| 800 | Roboflow | Kim loại | 84,00% | 81,22% | 82,58% |
| 800 | Roboflow | Giấy | 77,48% | 88,57% | 82,65% |
| 800 | Roboflow | Nhựa | 74,84% | 73,76% | 74,30% |
| 800 | YOLO | Thủy tinh | 0% | 0% | 0% |
| 800 | YOLO | Kim loại | 37,25% | 74,77% | 49,72% |
| 800 | YOLO | Giấy | 69,24% | 68,70% | 68,97% |
| 800 | YOLO | Nhựa | 49,86% | 53,72% | 51,72% |
| 800 | Fusion | Thủy tinh | 93,57% | 31,11% | 46,69% |
| 800 | Fusion | Kim loại | 58,68% | 85,27% | 69,52% |
| 800 | Fusion | Giấy | 76,43% | 81,69% | 78,97% |
| 800 | Fusion | Nhựa | 65,68% | 71,38% | 68,42% |

### Đồng thuận trong Fusion

| Size | Ghép detection từ cả hai nguồn | Cùng dự đoán lớp | Bất đồng / cần kiểm tra | Chỉ từ Roboflow | Chỉ từ YOLO |
|---:|---:|---:|---:|---:|---:|
| 960 | 4.066 | 2.032 | 2.034 | 3.415 | 8.140 |
| 800 | 3.915 | 2.001 | 1.914 | 3.458 | 5.779 |

### Nhận xét theo stage

- **Roboflow** đạt accuracy lớp chính cao nhất ở cả hai size, khoảng 75,3–75,4%; khác biệt giữa size 960 và 800 rất nhỏ.
- **YOLO** đạt 47,26% ở size 960 và 48,88% ở size 800. Trong hai CSV, YOLO chỉ tạo 5 và 4 detection mang nhãn Thủy tinh; không ảnh nào có Thủy tinh là lớp chính, nên recall lớp này bằng 0%.
- **Fusion** có accuracy lớp chính khoảng 67% — thấp hơn Roboflow riêng, nhưng cao hơn YOLO riêng. Fusion tăng số detection và số ảnh có nhãn thật xuất hiện, nhưng tỷ lệ “tất cả detection cùng đúng” thấp hơn Roboflow.
- Ở size 960, Fusion có 4.066 detection được ghép từ hai nguồn; 2.034 trong số đó bất đồng và cần kiểm tra. Ở size 800, tương ứng là 3.915 và 1.914.
- Không thể tính các thước đo object detection chuẩn như IoU, mAP hoặc precision/recall theo bounding box từ `labels.txt`, vì tệp này chỉ có một nhãn lớp cho mỗi ảnh, không có bounding box thật. Các accuracy/precision/recall/F1 phía trên là **đánh giá phân loại ở mức ảnh**, không phải mAP.

## Tệp nguồn

- [CSV tổng hợp — size 960](./results/automatic_run/20261130_195012_726357/detection_summary.csv)
- [CSV chi tiết — size 960](./results/automatic_run/20261130_195012_726357/detection_details.csv)
- [CSV tổng hợp — size 800](./results/automatic_run/20261130_173924_778045/detection_summary.csv)
- [CSV chi tiết — size 800](./results/automatic_run/20261130_173924_778045/detection_details.csv)
