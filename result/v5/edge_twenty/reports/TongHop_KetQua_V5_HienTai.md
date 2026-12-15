# V5 Full — Kết quả cấu hình chính edge_twenty

**V5 Full = RGM (edge_twenty, Raw + robust) + AFH + fusion.** **+ RGM** là ablation duy nhất: dùng đúng checkpoint RGM của V5 Full, bỏ AFH và fusion. Các cấu hình khác trong notebook 14 là thử nghiệm chọn cấu hình, không phải các ablation trong bảng chính.

Không tích hợp tiền xử lý lặp từ, Adaptive Fusion, UFF hoặc backbone GCN. Không ensemble seed hoặc chọn model khác nhau theo tập test.

## Tên mô hình dùng trong báo cáo

| Tên trình bày | Tên kỹ thuật trong CSV/code | Đầu ra dùng để dự đoán |
|---|---|---|
| **PRDetect train lại** | prdetect_retrained | Điểm của GCN2 đối chứng, ngưỡng xác suất 0,5 |
| **+ RGM** *(ablation duy nhất)* | `legacy` của `edge_twenty` | zL, ngưỡng 0 |
| **V5 Full (+ RGM + AFH)** | `full` của `edge_twenty` | min(zL,zA), ngưỡng 0 |

**RGM — Robust Graph Modeling:** khối cải tiến gồm backbone RGCN, projection, Pool3 + MLP và recipe train edge_twenty đã chốt. Dấu “+” biểu thị cải tiến phương pháp từ PRDetect, không phải giữ GCN cũ rồi thêm một backbone song song. Không quy toàn bộ mức tăng cho riêng RGCN hoặc edge dropout vì nhiều thành phần và recipe đã thay đổi.

**AFH — Aligned Feature Head:** head học từ embedding căn chỉnh subword (xA) kết hợp trạng thái node của RGM. Trong phiên bản V5 Full, bổ sung AFH đi kèm luật kết hợp min hai logit. AFH không độc lập với RGM và phép min không có tham số học.

So sánh **V5 Full − (+ RGM)** đo tác động của việc thêm **AFH cùng luật fusion**, không cô lập riêng edge dropout hay riêng AFH. Đầu ra AFH có thể dùng để chẩn đoán, nhưng không phải mô hình đã bỏ RGM và không xuất hiện như ablation thứ hai trong bảng chính.

## Cấu hình và quy trình

| Nội dung | Thiết lập chính |
|---|---|
| RGM (Robust Graph Modeling) | RGCN hai lớp, hidden 384, 12 basis, pool3 mean/max/attention |
| Projection | 768 → 768 không bias, khởi tạo identity rồi học, scale 0,5 |
| Cạnh | Token → head, 60 relation; không đảo hướng |
| Input / edge / hidden dropout RGM | **0 / 0,20 / 0,20** |
| RGM optimizer | AdamW LR 3e-4, weight decay 0,01; warmup 5% + cosine |
| RGM epoch / batch | 15 / 8 |
| RGM checkpoint | **Raw + robust**, không dùng EMA |
| AFH (Aligned Feature Head) | Ghép xA 768 + hL 384 → LayerNorm → Linear(1152,192) → GELU → Dropout(0,10) → Linear(192,1) → MeanPool |
| AFH optimizer / epoch / batch | AdamW LR 1e-4, weight decay 0,01 / 15 / 8 |
| Train loss hai giai đoạn | BCEWithLogits; AI weight 1,3, Human weight 1,0 |
| Model được cập nhật | Giai đoạn 1: RGM; giai đoạn 2: chỉ AFH, RGM đóng băng/eval |
| RoBERTa | Đóng băng ở cả hai giai đoạn |
| V5 Full (RGM + AFH) | min(zL,zA), ngưỡng 0; Human khi cả hai logit không âm |

Train dùng HC3 sạch. Robust policy chọn epoch theo accuracy thấp nhất giữa validation sạch và hai bản Repeat 25% tổng hợp; hòa xét mean accuracy rồi mean BCE. Giai đoạn 1 tính bằng zL; giai đoạn 2 tính bằng V5 Full. Không chọn epoch bằng test. AFH vẫn phụ thuộc trạng thái node RGM, không phải nhánh độc lập.

Xem [tài liệu kiến trúc chính](../../../../docs/V5_Full_KienTruc.md) và [notebook 14](../../../../notebooks/kaggle/v5/14_v5_full_six_legacy_configs_hc3.ipynb). Mặc định notebook giữ sáu đối chứng; đặt CONFIG_IDS = ['edge_twenty'] nếu chỉ chạy cấu hình chính.

## Kết quả trung bình ba bảng

Mean ± std mẫu giữa 5 seed (%). Trung bình điều kiện trong mỗi seed trước rồi tổng hợp giữa seed. Table 2/3 gồm đủ 5 điều kiện; Table 4 chỉ 4 nhiễu, không gồm Original.

| Bảng | PRDetect train lại | + RGM | V5 Full | Δ V5 − PRDetect | Δ V5 − (+ RGM) |
|---|---:|---:|---:|---:|---:|
| table2 | 98,44 ± 0,48 | 98,59 ± 0,24 | **98,67 ± 0,26** | +0,23 | +0,08 |
| table3 | 68,58 ± 1,03 | 71,99 ± 3,49 | **80,93 ± 3,21** | +12,34 | +8,94 |
| table4 | 82,42 ± 1,48 | 90,96 ± 1,51 | **91,02 ± 1,46** | +8,60 | +0,06 |

## Accuracy từng điều kiện

Mean lớn nhất giữa PRDetect, PRDetect + RGM và V5 mỗi hàng được in đậm; hòa thì in đậm cùng nhau. Đây là so sánh mean, không phải kiểm định thống kê.

| Điều kiện | PRDetect train lại | + RGM | V5 Full | Δ V5 − PRDetect |
|---|---:|---:|---:|---:|
| table2 · Original | 98,54 ± 0,45 | **98,64 ± 0,30** | 98,62 ± 0,34 | +0,08 |
| table2 · Synonym 5% | 98,56 ± 0,47 | 98,62 ± 0,30 | **98,66 ± 0,30** | +0,10 |
| table2 · Synonym 10% | 98,42 ± 0,55 | 98,62 ± 0,23 | **98,70 ± 0,25** | +0,28 |
| table2 · Synonym 20% | 98,38 ± 0,50 | 98,60 ± 0,27 | **98,70 ± 0,25** | +0,32 |
| table2 · Synonym 30% | 98,30 ± 0,46 | 98,48 ± 0,22 | **98,66 ± 0,22** | +0,36 |
| table3 · Original | 69,82 ± 1,02 | 73,42 ± 3,32 | **82,14 ± 3,02** | +12,32 |
| table3 · Synonym 5% | 69,14 ± 1,21 | 72,42 ± 3,37 | **81,72 ± 3,15** | +12,58 |
| table3 · Synonym 10% | 68,78 ± 0,94 | 71,96 ± 3,45 | **81,24 ± 3,28** | +12,46 |
| table3 · Synonym 20% | 67,92 ± 1,02 | 71,38 ± 3,62 | **80,34 ± 3,33** | +12,42 |
| table3 · Synonym 30% | 67,26 ± 1,10 | 70,78 ± 3,79 | **79,20 ± 3,43** | +11,94 |
| table4 · Original | 98,54 ± 0,45 | **98,64 ± 0,30** | 98,62 ± 0,34 | +0,08 |
| table4 · Insert 25% | 87,92 ± 2,21 | 93,72 ± 1,17 | **93,78 ± 1,12** | +5,86 |
| table4 · Repeat 25% | 97,36 ± 0,11 | 98,02 ± 0,40 | **98,14 ± 0,28** | +0,78 |
| table4 · Replace 25% | 72,70 ± 3,10 | 85,68 ± 3,08 | **85,70 ± 3,07** | +13,00 |
| table4 · Delete 25% | 71,68 ± 1,24 | 86,40 ± 1,86 | **86,44 ± 1,81** | +14,76 |


## Nhận xét chính

- V5 Full có mean accuracy cao hơn PRDetect train lại ở **15/15 điều kiện**, tương ứng 14 nguồn văn bản. HC3 Original lặp giữa Table 2 và 4, không phải hai phép đo độc lập.
- Table 3 là nơi lợi ích thêm AFH rõ nhất: **71,99 → 80,93%**, tăng **8,94 điểm** so RGM.
- Table 4 chủ yếu giữ độ bền vốn có của RGM: **90,96 → 91,02%**, tăng **0,06 điểm**. Không gọi đó là cải thiện lớn do thêm head.
- Repeat V5 Full đạt **98,14 ± 0,28%**, so PRDetect **97,36 ± 0,11%**, không cần tiền xử lý.
- Trên HC3 sạch, V5 Full 98,62% thấp hơn RGM 98,64% nhưng vẫn cao hơn PRDetect 98,54%. Không khẳng định V5 Full luôn hơn từng đầu riêng.
- Chọn edge_twenty vì hướng cân bằng giữa chuyển miền và độ bền. Pool_max vẫn có Table 4 cao hơn trong đối chứng; không sửa hoặc ghép số liệu của nó vào V5 chính.

## Checkpoint chính

| Seed | Epoch Raw RGM | Epoch AFH |
|---:|---:|---:|
| 2020 | 13 | 3 |
| 2022 | 11 | 15 |
| 2024 | 9 | 8 |
| 2025 | 13 | 7 |
| 2026 | 11 | 6 |

- [ZIP checkpoint chính](../checkpoints/edge_twenty_hc3_5seeds.zip) chứa đúng 5 cặp: RGM `edge_twenty/seed{seed}/raw_robust.pt` và AFH `edge_twenty/seed{seed}/aligned_head.pt`.
- [Manifest nguồn và SHA-256](../checkpoints/manifest.json) ghi vị trí trong ZIP lịch sử và hash từng file. Không dùng checkpoint EMA, ai_heavier cũ hoặc head của cấu hình khác.
- Đây là thống kê 5 model theo seed, không phải dự đoán ensemble.

## Nguồn, đối chứng và lịch sử

- [CSV chính theo seed](results_by_seed.csv): **225 dòng** (5 seed × 15 điều kiện × 3 mô hình/mốc). [CSV trung bình theo seed](table_average_by_seed.csv): **45 dòng**. Số liệu lọc từ nguồn, không tính lại hay làm tròn.
- [CSV nguồn 1.800 dòng](../../experiments/full_selected6/full_selected6_summary/results_by_seed.csv) giữ cả sáu cấu hình và đầu ra AFH để chẩn đoán.
- [Báo cáo V5 Full và RGM sáu cấu hình](../../experiments/full_selected6/TongHop_V5_Full_vs_Legacy_6CauHinh.md), có F1 Human, AUROC, recall, chênh lệch và bảng ghép với pool_max.
- [Thử nghiệm chọn RGM qua 22 cấu hình](../../experiments/legacy_selection/TongHop_Ablation13_KetQuaHienCo.md) giữ các đối chứng Raw/EMA và tiêu chí chọn checkpoint; không phải 22 ablation của bảng chính.
- [Báo cáo dropout lịch sử](../../experiments/dropout/Legacy_Dropout_5seeds_vs_PRDetect_Retrained.md) giữ các số input_drop/edge_drop/input_edge_drop trước khi chốt edge_twenty; không gộp các recipe này với kết quả hiện tại.
- 450 accuracy RGM trong lượt V5 Full sáu cấu hình tái lập đúng ablation; hai sai khác AUROC nhỏ được ghi trong báo cáo nguồn.

## Giới hạn

Mean thắng 15 điều kiện không đồng nghĩa thắng mỗi seed hoặc có ý nghĩa thống kê. Cấu hình được chốt sau khi xem benchmark; cần holdout độc lập để xác nhận. Không thay đổi test, không tối ưu ngưỡng theo test. Các thử nghiệm GCN, UFF, Adaptive Fusion và Repeat repair chưa thuộc V5 chính. Việc cập nhật tài liệu không tự refactor code hoặc đổi mặc định của các notebook lịch sử.
