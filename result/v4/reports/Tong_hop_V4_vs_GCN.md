# Tổng hợp V4 hiện tại và GCN tác giả train lại

V4 hiện tại là cấu hình Abla1: **RGCN EMA × A1**, tắt struct feature và tắt swap trong huấn luyện. Báo cáo này dùng baseline V4 gốc, chưa thêm EdgeCov, relation contrast hoặc các cơ chế thử nghiệm khác.

Hai cột **RGCN EMA** và **A1** là kết quả từng nhánh chạy riêng. Cột **V4 = EMA × A1** dùng tích xác suất Human của hai nhánh, sau đó phân loại ở ngưỡng 0,5. PRDetect train lại cũng lấy accuracy tại ngưỡng 0,5 (`raw_accuracy`), không lấy accuracy sau hiệu chuẩn Human95.

**Phạm vi:** đủ 5 seed 2020, 2022, 2024, 2025, 2026 trên toàn bộ 15 điều kiện của Table 2/3/4 (14 tập dữ liệu riêng biệt vì HC3 Original xuất hiện ở cả Table 2 và Table 4), mỗi tập 1.000 mẫu. Các bảng đầu báo cáo trình bày ba tập đại diện; phần chi tiết bên dưới bao phủ đầy đủ từng điều kiện và trung bình bảng. Không gộp kết quả EMA/fusion của cấu hình V3 cũ vào V4 hiện tại.

## Accuracy trung bình ± độ lệch chuẩn giữa 5 seed (%)

Độ lệch chuẩn mẫu dùng ddof=1; không phải khoảng tin cậy. In đậm trung bình cao nhất trong mỗi hàng, kể cả đồng hạng. Δ tính theo điểm phần trăm từ số chưa làm tròn.

| Tập đại diện | PRDetect train lại | RGCN EMA | A1 | V4 = EMA × A1 | Δ V4 − GCN |
|---|---:|---:|---:|---:|---:|
| Table 2 · HC3 sạch | 98,54 ± 0,45 | 98,84 ± 0,15 | **99,00 ± 0,35** | 98,88 ± 0,28 | +0,34 |
| Table 3 · GPT-3.5 0% | 69,82 ± 1,02 | 69,34 ± 1,99 | **87,40 ± 1,65** | 86,94 ± 1,54 | +17,12 |
| Table 4 · HC3 Replace 25% | 72,70 ± 3,10 | **81,94 ± 2,37** | 50,94 ± 0,27 | 81,92 ± 2,34 | +9,22 |

## Accuracy theo từng seed (%)

| Tập đại diện | Seed | PRDetect train lại | RGCN EMA | A1 | V4 = EMA × A1 | Δ V4 − GCN |
|---|---:|---:|---:|---:|---:|---:|
| Table 2 · HC3 sạch | 2020 | **98,60** | **98,60** | 98,40 | 98,40 | −0,20 |
| Table 2 · HC3 sạch | 2022 | 98,90 | 99,00 | **99,10** | 99,00 | +0,10 |
| Table 2 · HC3 sạch | 2024 | 97,80 | 98,80 | **99,20** | 99,10 | +1,30 |
| Table 2 · HC3 sạch | 2025 | 98,90 | 98,90 | **99,00** | 98,90 | +0,00 |
| Table 2 · HC3 sạch | 2026 | 98,50 | 98,90 | **99,30** | 99,00 | +0,50 |
| Table 3 · GPT-3.5 0% | 2020 | 69,20 | 69,30 | **84,50** | 84,30 | +15,10 |
| Table 3 · GPT-3.5 0% | 2022 | 69,90 | 69,00 | **88,60** | 88,10 | +18,20 |
| Table 3 · GPT-3.5 0% | 2024 | 70,10 | 66,60 | **88,00** | 87,70 | +17,60 |
| Table 3 · GPT-3.5 0% | 2025 | 68,60 | 72,20 | **87,80** | 86,90 | +18,30 |
| Table 3 · GPT-3.5 0% | 2026 | 71,30 | 69,60 | **88,10** | 87,70 | +16,40 |
| Table 4 · HC3 Replace 25% | 2020 | 76,40 | **80,10** | 51,40 | **80,10** | +3,70 |
| Table 4 · HC3 Replace 25% | 2022 | 73,20 | **82,80** | 50,70 | **82,80** | +9,60 |
| Table 4 · HC3 Replace 25% | 2024 | 67,90 | **82,90** | 50,90 | **82,90** | +15,00 |
| Table 4 · HC3 Replace 25% | 2025 | 73,80 | **84,90** | 50,80 | 84,80 | +11,00 |
| Table 4 · HC3 Replace 25% | 2026 | 72,20 | **79,00** | 50,90 | **79,00** | +6,80 |

## Chỉ số bổ sung của hai nhánh và V4 (%)

F1 lấy Human làm lớp dương. Recall AI/Human là tỷ lệ nhận đúng của từng lớp. Các giá trị dưới đây là trung bình 5 seed.

| Tập đại diện | Mô hình | F1 Human | AUROC | Recall AI | Recall Human |
|---|---|---:|---:|---:|---:|
| Table 2 · HC3 sạch | RGCN EMA | 98,86 | 99,82 | 98,58 | 99,09 |
| Table 2 · HC3 sạch | A1 | 99,01 | 99,94 | 99,07 | 98,93 |
| Table 2 · HC3 sạch | V4 = EMA × A1 | 98,89 | 99,95 | 99,51 | 98,26 |
| Table 3 · GPT-3.5 0% | RGCN EMA | 76,22 | 87,59 | 40,52 | 98,16 |
| Table 3 · GPT-3.5 0% | A1 | 87,02 | 93,30 | 89,88 | 84,92 |
| Table 3 · GPT-3.5 0% | V4 = EMA × A1 | 86,46 | 93,36 | 90,16 | 83,72 |
| Table 4 · HC3 Replace 25% | RGCN EMA | 84,88 | 97,84 | 63,48 | 99,96 |
| Table 4 · HC3 Replace 25% | A1 | 67,31 | 93,78 | 0,89 | 99,80 |
| Table 4 · HC3 Replace 25% | V4 = EMA × A1 | 84,84 | 98,62 | 63,64 | 99,76 |

## Nhận xét

- V4 vượt GCN tác giả train lại theo accuracy trung bình 5 seed trên cả ba tập đại diện. Kết luận ở đây dành cho ba tập đại diện; so sánh đầy đủ từng điều kiện và trung bình bảng nằm bên dưới.
- A1 riêng đạt điểm cao nhất trên HC3 sạch và GPT-3.5; RGCN EMA riêng đạt điểm cao nhất trên Replace. Fusion giúp kết hợp thế mạnh giữa các điều kiện, nhưng không vượt nhánh tốt nhất trên từng tập.
- Trên Replace, RGCN EMA đạt 81,94%; A1 đạt 50,94%; V4 đạt 81,92%. Đây đều là trung bình đủ 5 seed, khác các báo cáo đối chiếu chỉ dùng 4 seed.
- Mốc 84,70% từng được nhắc trong báo cáo V3 Full là kết quả V3 trên nhóm 3 seed; không phải điểm GCN tác giả train lại trên 5 seed. PRDetect train lại trong bảng này đạt 72,70% trên Replace.

## Nguồn và cách tổng hợp

- V4 đầy đủ: [ZIP kết quả 5 seed Table 2/3/4](../runs/v4_ema_a1_5seeds_table2_table3_table4.zip), gồm `manifest.json`, `checkpoint_manifest.json`, `evaluation_config.json`, `branches_by_seed.csv`, `results_by_seed.csv` và dự đoán từng mẫu. Đã kiểm tra đủ 225 dòng nhánh và 75 dòng fusion theo điều kiện/seed; accuracy và F1 tính lại khớp CSV.
- Ba tập đại diện đã đối chiếu accuracy từng seed/nhánh với [dữ liệu baseline cũ](EdgeCov_vs_V4.json), chỉ dùng các dòng `model="V4"`; kết quả khớp toàn bộ.
- PRDetect train lại: [author_human95_control.json](../../v3/retrained/source_calibration/author_human95_control.json), trường `per_run[].raw_accuracy`, ghép đúng seed, split, suite và condition.
- [Manifest checkpoint V4](../checkpoints/current/manifest.json). Hai nhánh ghép cùng seed; không ensemble giữa các seed.
- Báo cáo là phép tổng hợp kết quả đã có; không huấn luyện lại, không đổi ngưỡng theo test.

## Chi tiết Table 2, Table 3 và Table 4 — mean ± std của 5 seed

Mỗi dòng là **accuracy trung bình ± độ lệch chuẩn mẫu (ddof=1)** trên đủ 5 seed 2020, 2022, 2024, 2025, 2026; đơn vị %. In đậm trung bình cao nhất trong mỗi hàng, kể cả đồng hạng.

Cả ba cột RGCN EMA, A1 và V4 được tính lại từ [ZIP V4 đầy đủ](../runs/v4_ema_a1_5seeds_table2_table3_table4.zip). SHA-256 của cả 10 checkpoint khớp [manifest V4 hiện tại](../checkpoints/current/manifest.json); hash nguồn (chuẩn hóa CRLF thành LF), chỉ số mẫu và nhãn khớp dữ liệu trong dự án. Tích xác suất EMA × sigmoid(logit A1) khớp dự đoán fusion từng mẫu; accuracy và F1 khớp CSV trong ZIP. Không sử dụng EMA/fusion từ bộ V3 cũ.

### Table 2

| Điều kiện | PRDetect train lại | RGCN EMA | A1 | V4 = EMA × A1 |
|---|---:|---:|---:|---:|
| Original | 98,54 ± 0,45 | 98,84 ± 0,15 | **99,00 ± 0,35** | 98,88 ± 0,28 |
| Synonym 5% | 98,56 ± 0,47 | 98,84 ± 0,13 | **99,02 ± 0,25** | 98,90 ± 0,19 |
| Synonym 10% | 98,42 ± 0,55 | 98,74 ± 0,23 | **99,02 ± 0,25** | 98,90 ± 0,19 |
| Synonym 20% | 98,38 ± 0,50 | 98,70 ± 0,19 | **99,08 ± 0,16** | 99,00 ± 0,12 |
| Synonym 30% | 98,30 ± 0,46 | 98,56 ± 0,11 | 98,90 ± 0,16 | **98,96 ± 0,15** |
| Trung bình 5 điều kiện | 98,44 ± 0,48 | 98,74 ± 0,13 | **99,00 ± 0,21** | 98,93 ± 0,17 |

Dòng trung bình bảng: lấy trung bình các điều kiện trong từng seed trước, rồi tính mean ± std giữa 5 seed.

### Table 3

| Điều kiện | PRDetect train lại | RGCN EMA | A1 | V4 = EMA × A1 |
|---|---:|---:|---:|---:|
| Original | 69,82 ± 1,02 | 69,34 ± 1,99 | **87,40 ± 1,65** | 86,94 ± 1,54 |
| Synonym 5% | 69,14 ± 1,21 | 68,32 ± 2,56 | **87,84 ± 1,15** | 87,58 ± 1,34 |
| Synonym 10% | 68,78 ± 0,94 | 68,02 ± 2,46 | **87,78 ± 1,07** | 87,54 ± 1,29 |
| Synonym 20% | 67,92 ± 1,02 | 66,96 ± 2,72 | **87,88 ± 0,77** | 87,66 ± 0,84 |
| Synonym 30% | 67,26 ± 1,10 | 66,52 ± 2,45 | 87,38 ± 0,56 | **87,44 ± 0,55** |
| Trung bình 5 điều kiện | 68,58 ± 1,03 | 67,83 ± 2,42 | **87,66 ± 0,88** | 87,43 ± 1,00 |

Dòng trung bình bảng: lấy trung bình các điều kiện trong từng seed trước, rồi tính mean ± std giữa 5 seed.

### Table 4

| Điều kiện | PRDetect train lại | RGCN EMA | A1 | V4 = EMA × A1 |
|---|---:|---:|---:|---:|
| Original | 98,54 ± 0,45 | 98,84 ± 0,15 | **99,00 ± 0,35** | 98,88 ± 0,28 |
| Insert 25% | 87,92 ± 2,21 | **91,54 ± 1,17** | 51,54 ± 0,36 | 91,48 ± 1,18 |
| Repeat 25% | 97,36 ± 0,11 | 97,32 ± 0,40 | 66,22 ± 2,69 | **97,52 ± 0,28** |
| Replace 25% | 72,70 ± 3,10 | **81,94 ± 2,37** | 50,94 ± 0,27 | 81,92 ± 2,34 |
| Delete 25% | 71,68 ± 1,24 | **82,08 ± 2,30** | 51,34 ± 0,36 | **82,08 ± 2,22** |
| Trung bình 4 loại nhiễu (không gồm Original) | 82,42 ± 1,48 | 88,22 ± 1,43 | 55,01 ± 0,90 | **88,25 ± 1,37** |

Dòng trung bình bảng: lấy trung bình các điều kiện trong từng seed trước, rồi tính mean ± std giữa 5 seed. Table 4 loại Original khỏi trung bình.

## So sánh PRDetect train lại, V3 và V4 theo từng điều kiện

Accuracy (%), ngưỡng 0,5. Mỗi ô là **trung bình ± độ lệch chuẩn mẫu (ddof=1)** trên đủ 5 seed 2020, 2022, 2024, 2025, 2026. In đậm trung bình lớn nhất trong hàng, kể cả đồng hạng.

**Quy ước V3 trong ba bảng này:** V3 RAW baseline bật struct + swap, dùng bộ đánh giá RAW/EMA có đủ 5 seed. V4 là baseline hiện tại (Abla1, RGCN EMA × A1, tắt struct và swap). Các kết quả V3 Full 3 seed và V3 EMA thuộc các bộ đối chiếu khác.

GCN và V3 được tổng hợp từ bảng accuracy từng điều kiện theo seed trong [báo cáo nguồn](../../v3/retrained/EMA_A1_5seed_vs_GCN_V3.md); GCN đã đối chiếu với `raw_accuracy` trong [dữ liệu GCN](../../v3/retrained/source_calibration/author_human95_control.json). V4 dùng kết quả fusion trong [ZIP V4 đầy đủ](../runs/v4_ema_a1_5seeds_table2_table3_table4.zip).

### Table 2 — PRDetect / V3 / V4

| Điều kiện | PRDetect train lại | V3 | V4 | Δ V4 − PRDetect (điểm %) |
|---|---:|---:|---:|---:|
| Original | 98,54 ± 0,45 | 98,44 ± 0,18 | **98,88 ± 0,28** | +0,34 |
| Synonym 5% | 98,56 ± 0,47 | 98,32 ± 0,34 | **98,90 ± 0,19** | +0,34 |
| Synonym 10% | 98,42 ± 0,55 | 98,30 ± 0,24 | **98,90 ± 0,19** | +0,48 |
| Synonym 20% | 98,38 ± 0,50 | 98,16 ± 0,34 | **99,00 ± 0,12** | +0,62 |
| Synonym 30% | 98,30 ± 0,46 | 98,18 ± 0,28 | **98,96 ± 0,15** | +0,66 |
| Trung bình 5 điều kiện | 98,44 ± 0,48 | 98,28 ± 0,27 | **98,93 ± 0,17** | +0,49 |

### Table 3 — PRDetect / V3 / V4

| Điều kiện | PRDetect train lại | V3 | V4 | Δ V4 − PRDetect (điểm %) |
|---|---:|---:|---:|---:|
| Original | 69,82 ± 1,02 | 72,50 ± 2,72 | **86,94 ± 1,54** | +17,12 |
| Synonym 5% | 69,14 ± 1,21 | 71,34 ± 2,92 | **87,58 ± 1,34** | +18,44 |
| Synonym 10% | 68,78 ± 0,94 | 70,92 ± 2,76 | **87,54 ± 1,29** | +18,76 |
| Synonym 20% | 67,92 ± 1,02 | 70,28 ± 3,01 | **87,66 ± 0,84** | +19,74 |
| Synonym 30% | 67,26 ± 1,10 | 69,70 ± 3,04 | **87,44 ± 0,55** | +20,18 |
| Trung bình 5 điều kiện | 68,58 ± 1,03 | 70,95 ± 2,88 | **87,43 ± 1,00** | +18,85 |

### Table 4 — PRDetect / V3 / V4

| Điều kiện | PRDetect train lại | V3 | V4 | Δ V4 − PRDetect (điểm %) |
|---|---:|---:|---:|---:|
| Original | 98,54 ± 0,45 | 98,44 ± 0,18 | **98,88 ± 0,28** | +0,34 |
| Insert 25% | 87,92 ± 2,21 | **92,70 ± 1,31** | 91,48 ± 1,18 | +3,56 |
| Repeat 25% | 97,36 ± 0,11 | 97,30 ± 0,38 | **97,52 ± 0,28** | +0,16 |
| Replace 25% | 72,70 ± 3,10 | **82,88 ± 2,85** | 81,92 ± 2,34 | +9,22 |
| Delete 25% | 71,68 ± 1,24 | **84,24 ± 2,20** | 82,08 ± 2,22 | +10,40 |
| Trung bình 4 loại nhiễu | 82,42 ± 1,48 | **89,28 ± 1,63** | 88,25 ± 1,37 | +5,83 |

Dòng trung bình bảng lấy trung bình điều kiện trong từng seed trước, rồi tính mean ± std giữa 5 seed. Table 4 loại Original khỏi trung bình. Đã có đầy đủ kết quả V4 cho các mức synonym, Insert, Repeat và Delete trong cả hai nhóm bảng.

## Nhận xét trên toàn bộ điều kiện

- Table 2: V4 đạt 98,93%; chênh lệch so với GCN +0,49 điểm phần trăm và so với V3 RAW +0,65 điểm phần trăm.
- Table 3: V4 đạt 87,43%; chênh lệch so với GCN +18,85 điểm phần trăm và so với V3 RAW +16,48 điểm phần trăm.
- Table 4: V4 đạt 88,25%; chênh lệch so với GCN +5,83 điểm phần trăm và so với V3 RAW -1,03 điểm phần trăm.

Các chênh lệch trên là so sánh accuracy trung bình; không phải kiểm định ý nghĩa thống kê. Phạm vi kết luận giới hạn ở các tập, điều kiện và 5 seed đã đánh giá.
