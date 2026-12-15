# Kết quả PRDetect Research

## Bảng chính cho bài viết

| Tên | Mô hình dùng khi đánh giá |
|---|---|
| **PRDetect (train lại)** | Baseline GCN của nhóm, không phải checkpoint hoặc số công bố của tác giả |
| **+ RGM** *(ablation duy nhất)* | RGM `edge_twenty`, Raw + robust; dự đoán bằng `zL` |
| **V5 Full** | Cùng checkpoint RGM, thêm AFH và dự đoán bằng `min(zL,zA)` |

Chênh lệch **V5 Full − (+ RGM)** đo phần thêm AFH **cùng** luật fusion. Đầu ra AFH riêng và các cấu hình thay thế không phải ablation chính thức. Không thay số của cấu hình chính bằng số từ thử nghiệm khác.

- [Báo cáo V5 Full](v5/edge_twenty/reports/TongHop_KetQua_V5_HienTai.md), [CSV từng seed](v5/edge_twenty/reports/results_by_seed.csv) và [CSV trung bình từng bảng](v5/edge_twenty/reports/table_average_by_seed.csv).
- [ZIP checkpoint chính](v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip) và [manifest](v5/edge_twenty/checkpoints/manifest.json): 5 cặp RGM/AFH, seed 2020/2022/2024/2025/2026. Dùng cùng ZIP cho hai tham số checkpoint trong [hướng dẫn V5](../prdetect_v5/README.md).
- [PRDetect train lại trên HC3](baselines/prdetect_retrained/hc3/reports/Author_GCN_HC3__5Seed_Summary.md) và [PRDetect train lại trên GPT](baselines/prdetect_retrained/gpt35/reports/Author_GCN_GPT35_Table2_Table3_3Seed_Summary.md) là hai nguồn đối chứng riêng. Không gộp số paper với baseline train lại.

## Nơi lưu từng nhóm

| Nhóm | Nội dung |
|---|---|
| [v5/edge_twenty/](v5/edge_twenty/) | Kết quả chính, ablation + RGM, checkpoint nhỏ và nguồn SHA-256 |
| [v5/experiments/](v5/experiments/) | Nguồn kết quả cục bộ của sweep RGM, 6 cấu hình Full, dropout và ai_heavier; không đưa lên Git. Xem [lịch sử cải tiến](../docs/PRDetect_TongHop_NenTang_Va_LichSu.md#lich-su) để đọc kết luận đã hợp nhất |
| [v5/extra_benchmarks/](v5/extra_benchmarks/README.md) | Dành cho output notebook 16A/16B; không nhập vào bảng chính Table 2/3/4 |
| [v4/](v4/) | Báo cáo V4, các run, thử nghiệm và [checkpoint V4 hiện tại](v4/checkpoints/current/) |
| [v3/](v3/) | Tách [V1_swap lịch sử](v3/v1_swap/) khỏi [các run V3 train lại](v3/retrained/) |
| [baselines/](baselines/) | Đối chứng PRDetect theo miền train và log GCN/RGCN cũ |
| [archive/](archive/) | V1/V2, checkpoint V4 dự phòng, ZIP gốc và [bản đồ đổi đường dẫn](archive/path_migration.csv) |

## Lưu trữ và truy vết

- Bảng chính lọc từ kết quả đã có, **không train/test lại và không đổi số liệu**. CSV giữ ID mô hình kỹ thuật `prdetect_retrained`, `legacy`, `full`.
- Giữ [ZIP notebook 13 gốc](archive/raw_exports/v5_notebook13_original.zip), [snapshot cũ](archive/raw_exports/result_legacy_snapshot.zip) và các gói phục hồi trong lịch sử. Không xóa bản nào chỉ vì trùng kích thước hoặc tên file.
- [Bản đồ di chuyển](archive/path_migration.csv) ghi đường dẫn cũ, mới và số byte trước khi chỉnh tham chiếu Markdown. Tên nguồn lịch sử bên trong JSON/ZIP được giữ nguyên; đó là metadata của run cũ.
- Git chỉ đưa vào phạm vi theo dõi các báo cáo và manifest đã chọn; checkpoint, ZIP và dữ liệu chạy lớn vẫn là artifact cục bộ. Output tạm của các lệnh V5 và bundle Kaggle vẫn ở [output/v5/](../output/v5/). Không cần đóng gói hoặc upload lại bundle 16A/16B vì việc chuyển thư mục này.
