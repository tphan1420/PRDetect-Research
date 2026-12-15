# PRDetect — nền tảng, baseline và lịch sử nghiên cứu

Tài liệu hợp nhất chín báo cáo V3/V4 cũ sau khi repo chuyển sang **V5 Full / edge_twenty**. Các số dưới đây được giữ từ báo cáo/artifact lịch sử, **không phải kết quả chạy lại sau refactor**. Không gộp các nhóm seed, checkpoint hoặc protocol khác nhau thành một thí nghiệm.

## Mục lục

1. [Trạng thái hiện tại và bản đồ mã nguồn](#hien-tai)
2. [Quy tắc so sánh kết quả](#quy-tac)
3. [V3 Baseline: kiến trúc và kết quả lịch sử](#v3-baseline)
4. [Sweep V3 ban đầu](#v3-sweep)
5. [V3 hiệu chỉnh và kết hợp A1](#v3-hieu-chinh)
6. [Những hướng đã thử và kết quả âm](#lich-su)
7. [V4 EdgeCov và các thử nghiệm đã ngừng](#edgecov)
8. [Bài học từ đề xuất chưa kiểm chứng](#gia-thuyet)
9. [Cách chạy và tái lập](#tai-lap)
10. [Bảo toàn checkpoint và lịch sử dọn code](#bao-toan)
11. [Xử lý chín báo cáo nguồn](#bao-cao-nguon)

<a id="hien-tai"></a>
## 1. Trạng thái hiện tại và bản đồ mã nguồn

**V5 edge_twenty là cấu hình chính; V3/V4 là baseline và lịch sử.** Không dùng các câu “V3 là hướng chính” trong tài liệu cũ để mô tả trạng thái hiện tại.

| Phạm vi | Đặc điểm | Điểm vào hiện có |
|---|---|---|
| PRDetect GCN baseline | Đồ thị phụ thuộc, feature RoBERTa, GCN | [gcn.py](../gcn.py), [GCN2.py](../model/GCN2.py), [test.py](../test.py) |
| RGCN legacy | Phân biệt dependency relation; không đồng nhất với mọi phiên bản V3/V5 | [rgcn.py](../rgcn.py), [RGCN.py](../model/RGCN.py) |
| V3 Baseline / V1_swap | RGCN, structural features, syntax-aware swap, Pool3, EMA | [train_v3.py](../train_v3.py), [evaluate_v3_quang.py](../evaluate_v3_quang.py) |
| V4 | Hai backbone/phân loại: RGCN EMA và A1; kết hợp điểm xác suất | [v4.py](../v4.py), [train_v4.py](../train_v4.py) |
| **V5 edge_twenty** | Một backbone RGM Raw + robust, AFH dùng xAligned + hL; Full dùng min hai logit | [module V5](../prdetect_v5/README.md), [kiến trúc V5](V5_Full_KienTruc.md) |

Backbone dùng chung đã đổi tên thành [RGCNBackbone.py](../model/RGCNBackbone.py). Tên file thay đổi, phép tính và key state_dict không thay đổi. [building_graph.py](../building_graph.py), [dep_vocab.py](../dep_vocab.py), [dep_vocab.json](../dep_vocab.json) và [v3_a1_fusion.py](../v3_a1_fusion.py) vẫn có thành phần được luồng hiện tại sử dụng.

Nền tảng chung: văn bản -> spaCy token/dependency -> feature RoBERTa -> mô hình đồ thị -> phân loại văn bản. Dependency structure có thể hữu ích dưới một số phép thay từ, **không bất biến với mọi nhiễu**. GCN tác giả, GCN nhóm train lại, RGCN legacy và V3 là các mốc khác nhau. Bài báo tham khảo nằm tại [PRDetect PDF](../papers/2025.findings-naacl.464.pdf); số paper không thay thế baseline nhóm train lại.

V5 hiện tại giữ input dropout 0, edge dropout 0.20, hidden dropout 0.20 và AFH dropout 0.10. RGM đóng băng ở giai đoạn train AFH; không có tiền xử lý lặp từ, Adaptive Fusion, UFF hoặc GCN trong cấu hình chính. Kết quả V5 nằm ở [báo cáo hiện tại](../result/v5/edge_twenty/reports/TongHop_KetQua_V5_HienTai.md), không chép lại vào các bảng V3 bên dưới.

<a id="quy-tac"></a>
## 2. Quy tắc so sánh kết quả

- Nhãn 0 = AI, 1 = Human. Phân biệt logit và xác suất; ngưỡng logit 0 tương đương sigmoid 0.5 cho cùng một logit. Tích xác suất V4 và min logit V5 là hai luật khác nhau.
- Table 2: in-domain Original + synonym 5/10/20/30%. Table 3: cross-domain với cùng năm mức. Ghi rõ chiều train -> test.
- Table 4 có Original và bốn nhiễu Insert/Repeat/Replace/Delete 25%; **trung bình Table 4 chỉ tính bốn nhiễu**, không tính Original.
- Với báo cáo mới, tính trung bình điều kiện trong từng seed trước, rồi mean và sample std giữa seed (`ddof=1`). Trung bình các std của từng ô không phải std của trung bình bảng.
- **Ngoại lệ lịch sử:** mã tổng hợp Table 2 V1_swap dùng `numpy.std` mặc định (`ddof=0`). Giữ nguyên số ± đã lưu, không đổi nhãn thành sample std hoặc gộp trực tiếp với thống kê mới. Các ± lịch sử khác được chép theo nguồn; chỉ khẳng định sample std khi nguồn có quy ước rõ.
- Mean nhiều seed không phải ensemble. Chỉ báo ensemble khi thực sự ghép dự đoán giữa checkpoint.
- So sánh trực tiếp cần cùng dữ liệu, seed, nhãn/thứ tự mẫu, ngưỡng, checkpoint policy và protocol. Khác nhóm seed/run chỉ là so sánh mô tả.
- Không chọn epoch, ngưỡng hoặc cấu hình theo nhãn test. Nêu rõ benchmark đã được xem trong quá trình phát triển; không gọi benchmark đó là holdout mới.
- Accuracy/AUC/recall AI/Human trả lời các câu hỏi khác nhau. AUC cao không bảo đảm accuracy tại ngưỡng cố định cao; chênh lệch mean không tự chứng minh ý nghĩa thống kê hoặc nguyên nhân kiến trúc.

<a id="v3-baseline"></a>
## 3. V3 Baseline: kiến trúc và kết quả lịch sử

### 3.1. Phạm vi V1_swap

Nhóm checkpoint lịch sử `Quang_v3_V1_swap` / `p3fin_V1_swap` dùng HC3 train, seed **2021–2025**, `struct_mode=low`, `readout=pool3`, `aug=swap`. Không đồng nhất nhóm này với V3 RAW/dual_rawema seed 2020/2022/2024/2025/2026 ở mục 5, hoặc với RGM của V5.

| Thành phần | Cơ chế cần giữ khi tái lập |
|---|---|
| Feature | RoBERTa 768 chiều theo lookup token ID kiểu legacy; không tự đổi sang BPE aligned |
| Graph | Token là node; cạnh mặc định dependent -> head, có relation ID |
| RGCN | Basis decomposition; chuẩn hóa theo đích/relation, projection, LayerNorm, residual, GELU |
| Structural features | Depth, children và khoảng cách tới parent ở mức node |
| Readout | Ghép mean + max + attention (`pool3`) rồi MLP |
| Train | AdamW, warmup/cosine, clip gradient, EMA; BCE sạch và BCE swap trọng số bằng nhau |
| Chọn checkpoint | `lossaug`: validation BCE sạch + validation BCE swap seed cố định |

V3 lịch sử khoảng 4.59 triệu tham số, nhưng con số này không áp dụng tự động cho mọi cấu hình RGCN/V5.

### 3.2. Structural features và bất nhất mapping legacy

Trong mode `low`, cạnh non-self có relation `< R // 2` mới tham gia dựng parent forest và role cho swap. Với R=51, đó là ID 0–24; **message passing RGCN vẫn dùng mọi relation**.

| Feature node | Bucket | Chiều embedding |
|---|---|---:|
| Depth | min(depth, 31), duyệt parent giới hạn an toàn 64 bước | 16 |
| Children | min(children, 11) | 8 |
| Parent distance | floor(log2(abs(index - parent) + 1)), giới hạn 7; root distance 0 | 8 |

Ghép 32 chiều rồi chiếu sang hidden d, cộng vào node representation trước các lớp RGCN. GraphSet cũng tính tám thống kê graph, nhưng V1_swap báo cáo dùng `gfeat=0`, **không nối chúng vào readout**.

Builder một chiều dùng relation ID là nhãn dependency, không nhất thiết là hai nửa forward/reverse. Vì vậy ID cao có thể truyền thông tin nhưng không tham gia parent/swap. Đây là đặc điểm checkpoint lịch sử; sửa mapping phải là variant train lại riêng, không sửa inference để “sửa đúng” checkpoint cũ.

### 3.3. Syntax-aware swap

Mỗi graph lấy tỉ lệ ngẫu nhiên trong [0, 0.35], chọn node theo tỉ lệ đó, thay feature bằng donor cùng role dependency trong micro-batch. Role dùng mapping legacy; thiếu role dùng sentinel R // 2. Donor không bắt buộc cùng graph hoặc cùng nhãn; nhóm một node có thể tự lấy chính nó. Topology, structural features và nhãn không đổi.

```text
loss = 0.5 * BCE(logit_clean, y) + 0.5 * BCE(logit_swap, y)
selection_score = validation_BCE_clean + validation_BCE_swap
```

Không có KL/R-Drop trong V1_swap này. Micro-batch làm thay đổi donor pool, vì vậy không coi tăng effective batch bằng gradient accumulation là tương đương hoàn toàn.

### 3.4. Table 2 V1_swap: HC3, ngưỡng xác suất 0.5

Năm seed 2021–2025; ± theo tổng hợp lịch sử dùng `ddof=0`.

| Synonym | Accuracy (%) |
|---|---:|
| Original | 99.02 ± 0.16 |
| 5% | 99.04 ± 0.15 |
| 10% | 99.00 ± 0.17 |
| 20% | 98.98 ± 0.13 |
| 30% | 98.92 ± 0.12 |

Mean giảm 0.10 điểm phần trăm từ Original đến 30%. Ensemble năm checkpoint từng được báo riêng: 99.30/99.20/99.10/99.10/99.10%; **không dùng các số ensemble thay mean seed**.

### 3.5. Table 3 V1_swap: HC3 -> GPT-3.5-Mixed

Năm seed 2021–2025, ngưỡng 0.5; giữ các ± theo báo cáo cũ.

| Điều kiện | Accuracy (%) | AUC (%) | Recall AI (%) | Recall Human (%) |
|---|---:|---:|---:|---:|
| Original | 66.80 ± 1.50 | 90.24 ± 1.57 | 35.48 ± 3.37 | 98.12 ± 0.52 |
| Synonym 5% | 65.60 ± 1.87 | 90.42 ± 1.45 | 32.96 ± 4.08 | 98.24 ± 0.43 |
| Synonym 10% | 65.10 ± 1.89 | 90.35 ± 1.46 | 31.92 ± 4.14 | 98.28 ± 0.48 |
| Synonym 20% | 64.28 ± 1.88 | 90.32 ± 1.40 | 30.16 ± 3.98 | 98.40 ± 0.32 |
| Synonym 30% | 63.72 ± 1.75 | 90.14 ± 1.42 | 28.88 ± 3.63 | 98.56 ± 0.17 |

Giới hạn rõ nhất là nhiều AI bị nhận thành Human dù AUC cao. Không suy ra chỉ đổi ngưỡng sẽ giải quyết mọi domain/perturbation.

### 3.6. Table 4 V1_swap và GCN nhóm train lại

V3 seed 2021–2025; GCN seed 2024–2026. ± giữ theo báo cáo lịch sử, **không phải paired ablation cùng seed**.

| Điều kiện | V3 (%) | GCN (%) | Delta V3 - GCN (điểm %) |
|---|---:|---:|---:|
| Original | 99.02 ± 0.18 | 98.33 ± 0.83 | +0.69 |
| Insert 25% | 90.50 ± 1.26 | 86.87 ± 3.30 | +3.63 |
| Repeat 25% | 97.40 ± 0.37 | 96.47 ± 1.79 | +0.93 |
| Replace 25% | 76.90 ± 1.22 | 70.83 ± 2.95 | +6.07 |
| Delete 25% | 74.98 ± 1.64 | 70.17 ± 1.75 | +4.81 |
| **TB bốn nhiễu** | **84.95 ± 0.88** | **81.08 ± 2.30** | **+3.87** |

Đây là lợi thế mô tả của cấu hình V3 tổng thể trong các run đã lưu, chưa cô lập đóng góp riêng của RGCN, structural features, swap hoặc training protocol. Số std Original ở bảng này khác bảng Table 2; giữ nguyên theo nguồn, không ngầm đồng nhất cách tổng hợp.

Nguồn cục bộ: [tổng hợp V3 lịch sử](../result/v3/v1_swap/TongHopKetQua_V3_Quang_Table3_Table4.md). Thư mục kết quả V3 được Git ignore; các liên kết vào đó chỉ dùng khi có artifact trên máy. Các bảng tóm tắt vẫn nằm trong tài liệu này.

<a id="v3-sweep"></a>
## 4. Sweep V3 ban đầu

Sweep một seed 2024 dùng validation clean + swap để chọn cấu hình. Bảng dưới giữ phần có giá trị từ tài liệu chứa code `rgcn_plus.py` và log notebook; không duy trì bản code thứ hai trong Markdown.

| Cấu hình sweep | Epoch | Validation clean BCE | Validation swap BCE | Tổng selection score | Table 2 mean accuracy (%) |
|---|---:|---:|---:|---:|---:|
| V0_base | 8 | 0.0230 | 0.0660 | 0.0890 | 98.52 |
| **V1_swap** | **5** | **0.0220** | **0.0360** | **0.0580** | **99.16** |
| V2_swap_cons | 6 | 0.0255 | 0.0345 | 0.0600 | 98.78 |
| V3_both_cons | 7 | 0.0317 | 0.0521 | 0.0839 | 99.02 |
| V4_both_strong | 8 | 0.0411 | 0.0628 | 0.1039 | 98.84 |
| V5_both_nostruct | 10 | 0.0346 | 0.0511 | 0.0856 | 99.12 |

V1_swap thắng criterion validation; Table 2 được ghi để minh bạch, không phải criterion chọn. Epoch V1_swap cuối cho seed 2021–2025: 6, 7, 6, 8, 8. Các tên V4/V5 trong **sweep này chỉ là nhãn cấu hình V3**, không phải kiến trúc V4/V5 hiện tại.

<a id="v3-hieu-chinh"></a>
## 5. V3 hiệu chỉnh và kết hợp A1 — nhóm thí nghiệm khác

### 5.1. Hiệu chỉnh bằng validation nguồn

Sau khi chọn checkpoint, lấy phân vị 5% (`lower`) của điểm Human trên HC3 validation Human. Dùng một ngưỡng riêng cho từng checkpoint, áp lên mọi tập/độ nhiễu. Đây là **hiệu chỉnh quyết định**, không thay xếp hạng/AUC hoặc kiến trúc. Mục tiêu recall nguồn không bảo đảm recall miền mới.

| Nhóm | V3 RAW cũ | V3 hiệu chỉnh | V3 + A1 |
|---|---:|---:|---:|
| GPT sạch, không deterministic, seed 2020/2022/2024 | 73.17 ± 2.86 | 79.20 ± 1.14 | 86.10 ± 0.26 |
| GPT sạch, deterministic, năm seed | 69.86 ± 3.12 | 78.06 ± 1.16 | Không tổng hợp trong nguồn |

Đơn vị %, ± sample std theo báo cáo này. Seed 2024 chạy lại cho RAW 66.6%, hiệu chỉnh 80.3%, kết hợp 86.7%; giữ riêng, không tính thành seed thứ tư. File seed 2022 trùng SHA chỉ tính một lần.

Trên ba seed không deterministic: hiệu chỉnh tăng +6.03 điểm so RAW; bootstrap 95% theo văn bản [+4.77; +7.30]. So GCN train lại ở ngưỡng mặc định, tăng +9.47 điểm [+7.37; +11.53]. **Đối chứng GCN dùng cùng cách hiệu chỉnh chỉ còn chênh +1.50 điểm, CI [-0.40; +3.40] chứa 0**; chưa thể quy toàn bộ lợi thế cho kiến trúc. Bootstrap 2,000 lần, lấy mẫu phân tầng và cùng chỉ số văn bản giữa các seed; không đo bất định của việc train checkpoint mới.

Tập GPT validation được loại hai mẫu trùng test còn 998 văn bản: RAW 71.94 ± 3.87 -> hiệu chỉnh 77.42 ± 1.73%. Nguồn cũng ghi HC3 validation có 16 dòng trùng train và một nội dung trùng HC3 test; hiệu chỉnh lịch sử giữ split chính thức để tương thích run cũ. Không gọi đây là protocol đã loại trùng hoàn toàn hoặc áp dụng nó thay cho validation V5 hiện tại.

### 5.2. Nhóm dual_rawema có đủ Table 2/3/4

Seed 2020/2022/2024/2025/2026, run lịch sử tối đa 25 epoch; không trộn với nhóm 10 epoch ở trên. Đơn vị %, ± sample std theo nguồn.

| Phạm vi | GCN train lại | V3 RAW cũ | V3 hiệu chỉnh | V3 + A1 |
|---|---:|---:|---:|---:|
| Table 2 TB | 98.44 ± 0.48 | 98.28 ± 0.27 | 97.53 ± 0.54 | 98.67 ± 0.27 |
| Table 3 TB | 68.58 ± 1.03 | 70.95 ± 2.88 | 79.12 ± 0.50 | 86.94 ± 0.30 |
| Table 4 TB bốn nhiễu | 82.42 ± 1.48 | 89.28 ± 1.63 | 93.82 ± 0.60 | 89.30 ± 1.63 |

V3 hiệu chỉnh Table 3 từ Original đến 30%: 80.48/79.38/79.22/78.48/78.06%. Table 4 Insert/Repeat/Replace/Delete: 95.90/97.60/91.14/90.64%. GCN dùng cùng cách hiệu chỉnh đạt TB Table 2/3/4 lần lượt 96.92 ± 0.25 / 77.28 ± 1.44 / 89.38 ± 1.66%. Đổi ngưỡng có trade-off Table 2, không phải tăng đồng đều.

V3 + A1 ở báo cáo này dùng tích xác suất tại ngưỡng 0.5, **A1 cố định seed 2026** trong mọi run. Std kết hợp chỉ đo thay đổi checkpoint V3, không phải thay cả hai backbone theo seed như mọi protocol V4. A1 riêng có Table 3 TB 87.58% nhưng Table 4 TB 55.98%; ghép V3 làm Table 4 tốt hơn đáng kể. Kiểm tra CPU A1 trước đây khớp quyết định 119/120 mẫu, không phải tương đương số học tuyệt đối ở mọi môi trường.

### 5.3. Router A1/V3 lịch sử

Router logistic học từ thống kê từ/ngữ cảnh nguồn và thay từ nhân tạo. Mẫu bị coi nhiễu dùng V3 RAW hiệu chỉnh; còn lại dùng A1. Không phải Adaptive Gate của V5.

| Bốn seed 2020/2022/2024/2025 | HC3 sạch (%) | GPT sạch (%) | HC3 Replace 25% (%) |
|---|---:|---:|---:|
| GCN train lại | 98.55 | 69.45 | 72.83 |
| RAW × A1 | 98.20 | 85.75 | 86.50 |
| A1/V3 routed | 98.80 ± 0.41 | 88.23 ± 0.75 | 80.08 ± 1.11 |

Router tăng GPT sạch nhưng giảm Replace so với tích điểm; ba tập đại diện chưa chứng minh thắng toàn bộ ba bảng. Bổ sung seed 2026 từ protocol trước Dual cho mean 98.88/87.82/80.24%; không gộp vào nhóm bốn seed như thể cùng run. Bộ benchmark đã được xem khi phát triển router.

Nguồn chi tiết còn có: [paired calibration](../result/v3/retrained/source_calibration/paired_results.json), [GPT holdout](../result/v3/retrained/source_calibration/gpt35_holdout.json), [GCN cùng calibration](../result/v3/retrained/source_calibration/author_human95_control.json), [router](../result/v3/retrained/v3_a1_routing/paired_results.json).

<a id="lich-su"></a>
## 6. Những hướng đã thử và kết quả âm

Các số chỉ có ý nghĩa trong **cặp run của từng hàng**; baseline giữa ZIP có thể khác. Bảng này tóm tắt nhật ký cũ, không xác nhận lại mọi artifact và không phải danh sách đóng góp mới.

| Hướng | Bằng chứng/giới hạn lưu từ lịch sử | Quyết định lịch sử |
|---|---|---|
| GCN -> RGCN V1 | Cùng seed 2026: HC3 sạch 97.40 -> 98.60%; GPT sạch 64.90 -> 72.60%; Table 3 TB 63.40 -> 70.88%. Run train lại khác có thể thấp hơn nhiều | Giữ làm mốc; không đồng nhất checkpoint cũ và mới |
| V2 A1 aligned | GPT sạch 62.70 -> 86.90%, nhưng Insert 91.80 -> 51.70%, Delete 69.10 -> 51.60%, Repeat 97.00 -> 69.60% | Không chọn làm thay thế legacy đơn lẻ; ý tưởng aligned về sau dùng theo cơ chế khác |
| V2 A2 graph phân cấp hai chiều | Thử trong A1A2; chưa có ablation sạch chứng minh riêng A2 | Không quy toàn bộ lỗi V2 cho A2 |
| V2 A3 graph–sequence gate | GPT sạch 89.30%, sequence gate gần 1, graph gate khoảng 10^-6 | Bỏ; không chứng minh graph tốt hơn |
| Quality gate / graph-only | Graph-only GPT sạch 87.20% nhưng structural noise yếu; A1-only cũng tái hiện lỗi | Không quy lỗi chỉ cho fusion |
| A1 calibration | Insert/Delete/Repeat tăng 51.70/51.60/69.60 -> 84.10/84.40/92.60%; HC3/GPT sạch giảm xuống 71.30/50.80% | Một ngưỡng không cứu mọi miền; bỏ cấu hình |
| EMA bổ sung cho V1 | Seed 2026: GPT sạch 62.40 -> 60.80%, synonym 30% 59.90 -> 58.10%, Insert 89.30 -> 87.60% | Không chọn; không nhầm với EMA trong V3 |
| Frozen aligned RoBERTa / DeBERTa | Control RoBERTa sạch 99.00%, Insert/Delete/Repeat 51.60/51.40/69.00%; DeBERTa thiếu benchmark đầy đủ | Không kết luận mọi encoder subword đều thất bại |
| R-Drop RGCN | Seed 2025/2026: Table 3 61.03 -> 65.72%, vẫn dưới GCN 66.01%; Table 4 81.91 -> 85.10%, trên GCN 80.21% | Có lợi ích cục bộ, không chọn làm cấu hình chính |
| V3 train trên GPT | In-domain 98.35–98.55%; cross GPT -> HC3 84.85 -> 83.45% từ sạch tới 30% | Thiếu GCN train lại cùng chiều/seed để kết luận |
| CMixStyle | Table 3 66.59 -> 65.91%; Table 4 85.975 -> 85.275% | Không chọn |
| Class-preserving syntax swap | Table 3 65.89 -> 64.47%, giảm cả năm điều kiện; AUC cũng giảm | Không chọn |
| Restricted soft gates | Table 3 66.27 -> 64.69%, giảm cả năm điều kiện | Không chọn; không phải tái hiện LEACE/coordinate removal |
| Corrected structural mapping | Table 3 TB 64.24%, Table 4 TB 84.675%; ZIP được mô tả chỉ có variant, thiếu paired baseline | Không gán delta chính xác; không sửa checkpoint cũ |
| MeanLogit V3 | Có mô tả/code lịch sử, chưa tìm thấy benchmark trong nguồn tổng hợp | Không gán thành công hoặc thất bại |

Không dùng bảng này để bác bỏ toàn bộ một họ phương pháp. Ví dụ, A1-only yếu với structural noise không phủ định AFH có hL trong V5; gate không hiệu quả ở một run không chứng minh mọi fusion đều vô ích.

### Hướng đã ngừng: PEARL, LISA và PRISM-Lite

| Hướng | Ý tưởng đã thử | Bằng chứng giữ lại và quyết định |
|---|---|---|
| **PEARL-Lite** | Căn chỉnh token trước/sau edit để tạo nhãn edge retention, huấn luyện predictor một view rồi gán trọng số cạnh cho GCN. Cạnh không xác định do xóa token hoặc split/merge không bị gán âm. | Smoke chạy end-to-end. MLP cạnh sau 3 epoch có AUROC **0.4633**, dưới relation prior **0.5586**. Detector chỉ chạy **4 mẫu mỗi điều kiện**, không phải benchmark đầy đủ. Không đủ bằng chứng tốt hơn GCN; đã gỡ triển khai và hợp nhất audit/smoke vào đây. |
| **LISA-GCN Core** | Một GCN dùng chung trên cửa sổ bám ranh giới câu 96/128/160 token; trung bình logit theo văn bản, consistency đa độ dài và GroupDRO từ miền nguồn. | Có triển khai và kiểm tra cơ chế. Không có báo cáo benchmark đầy đủ trong nguồn đọc được để xác nhận cải thiện. Không dùng thay cho V3/V4/V5. |
| **PRISM-Lite** | Thử thêm cạnh tuần tự dự phòng trong câu và residual/LayerNorm trên GCN, nhắm tới trường hợp cây phụ thuộc bị thay đổi. | Là bản thử nghiệm rút gọn của đề xuất PRISM-Detect, không phải toàn bộ kiến trúc đề xuất. Không có bằng chứng được dùng trong bảng V5 chính. |

Đường dẫn mã, config và notebook của ba hướng trên đã được gỡ. Các output tạo trước đây và dữ liệu gốc không phải kết quả của V5.

Các pilot V3 tách riêng còn có **A1 paired margin**, dùng cặp sạch/thay từ để học readout, và **A1/V3 routing** mô tả ở mục 5.3. Router tăng GPT sạch nhưng đánh đổi Replace; không đưa vào luồng chạy hiện tại. Giữ A1 gốc, fusion đối chứng và calibration nguồn để tái lập kết quả baseline.

### V4: kết quả thử nghiệm không chọn

Đây là **ba tập đại diện**, không phải toàn bộ Table 2/3/4. Delta accuracy theo điểm phần trăm, so V4 EMA × A1 trên cùng nhóm seed tương ứng. Nguồn: [tổng hợp kết quả V4](../result/v4/reports/Tong_hop_cac_cai_tien_V4.md).

| Hướng | Seed | HC3 sạch | GPT sạch | Replace 25% | Bài học |
|---|---:|---:|---:|---:|---|
| Relation Response | 5 | −0.08 | −0.04 | +0.42 | Chỉ 2/5 seed tăng Replace; không chọn |
| Evidence Erasure | 2 | +0.05 | +0.80 | −4.35 | Tăng hai tập sạch nhưng giảm độ bền Replace |
| Decision Transport | 5 | −0.82 | −0.88 | +9.08 | Có đánh đổi; augmentation-only cũng tăng Replace +8.67 trên 4 seed, không quy toàn bộ lợi ích cho transport |
| Edge Covariance | 5 | −0.18 | −0.14 | −1.64 | Giảm cả ba accuracy trung bình |
| Relation Contrast | 4 | −0.10 | +0.28 | −2.77 | Có khác biệt giữa các run về checkpoint selection/môi trường, chưa cô lập tác dụng của loss |

Các nhánh A1 Background, A1 Fusion, Adaptive A1/EMA, các recipe bật/tắt struct/swap và graph gate được thử riêng. Chúng có dữ liệu chẩn đoán tại [kết quả V4](../result/v4/reports/) nhưng không thay V4 baseline hay V5 chính. V4 baseline giữ cặp checkpoint EMA và A1 riêng, không dùng head Background/Fusion.

### V5: các hướng chưa chọn

- **Graph gate, dual-view một backbone, syntax readout/embedding, thay projection/pooling, GCN và UFF:** nghiên cứu các cách biểu diễn hoặc ghép nhánh. Không phải cấu hình dùng trong bài và không dùng làm ablation thứ hai. Các kết quả đã lưu giữ trong [nhóm thử nghiệm V5](../result/v5/experiments/).
- **Dropout, ai_heavier và robust tuning:** là các lần chọn recipe, không phải cấu hình cuối. So sánh 5 seed đã lưu cho ai_heavier: Table 2/3/4 lần lượt **98.74 / 79.96 / 88.16%**; Full `edge_twenty` **98.67 / 80.93 / 91.02%**. Khác checkpoint Raw/EMA và head, nên không gán delta cho riêng edge dropout. [Nguồn](../result/v5/experiments/comparisons/SoSanh_V4_V5_ai_heavier_V5_edge_twenty.md)
- **Human98 và Repeat repair:** các pilot chỉnh ngưỡng hoặc văn bản, không áp vào V5 Full. Repeat repair chỉ minh họa tác động của tiền xử lý trên lỗi lặp liền kề; không suy thành ưu thế của kiến trúc. [Báo cáo lịch sử](../result/v5/experiments/dropout/Legacy_Dropout_5seeds_vs_PRDetect_Retrained.md)
- **AFH không hL:** pilot tách phụ thuộc vào trạng thái node RGM. Không dùng kết quả pilot thay cho V5 Full hay thêm vào bảng ablation chính.

Giữ notebook 13/14 để truy checkpoint RGM/AFH đã chọn, không quảng bá các cấu hình còn lại trong hai notebook đó thành đóng góp chính. Bảng chính chỉ có **PRDetect train lại, + RGM và V5 Full**.

<a id="edgecov"></a>
## 7. V4 EdgeCov: giả thuyết và thiết kế lịch sử

**Đã thử trên ba tập đại diện; không cải thiện V4 baseline trong các run đã đo và không nằm trong V5 chính.** Xem phần kết quả lịch sử trên và [báo cáo EdgeCov](../result/v4/reports/EdgeCov_vs_V4.md). Mô tả dưới đây bảo toàn ý tưởng, không phải hướng dẫn chạy.

Module thêm tương tác hai đầu cạnh vào message passing RGCN, không tạo classifier thứ ba. Thống kê theo **cùng relation, cùng văn bản**, không theo cả minibatch. Với nhóm n cạnh non-self:

```text
u = P * h_source; v = Q * h_destination           # rank mặc định 32
a = (u - mean_group(u)) / sqrt(mean_group((u - mean_group(u))^2) + eps)
b = (v - mean_group(v)) / sqrt(mean_group((v - mean_group(v))^2) + eps)
c = (n - 1)/(n + 4) * (a elementwise_mul b)
t_i = mean_incoming_edges(w_relation elementwise_mul c)
delta_i = 0.25 * tanh(gain) * tanh(W_out * t_i)
```

Cộng delta trước LayerNorm/GELU/residual; giữ thông điệp RGCN, Pool3 và MLP gốc. Self-loop và nhóm một cạnh không đóng góp. `gain=0` ban đầu để tương thích đầu ra baseline lúc khởi tạo; không bảo đảm tương đương sau train. Module mới học bằng BCE sạch, không loss phụ/teacher. Centering chỉ tạo tính chất dịch chuyển trong đường tương tác này, **không chứng minh toàn hệ thống bất biến với nhiễu**.

| Mode | Mục đích |
|---|---|
| standard | Baseline cùng protocol validation mới |
| uncentered | Giữ capacity/tương tác, bỏ trừ mean, dùng RMS |
| edgecov | Tương tác đã center và chuẩn hóa |

Protocol notebook đề xuất: 10 epoch, batch/microbatch 1/1, lr 5e-4, EMA 0.998, deterministic tắt; A1 cùng seed được nạp lại. Chọn checkpoint bằng BCE HC3 validation sạch, khác `lossaug` của baseline lịch sử, nên **phải có standard cùng protocol**. Fusion V4 ngưỡng 0.5; không chọn mode/gain theo test.

Mốc thiết kế d=384, R=51, hai lớp: thêm 76,994 tham số (4,576,970 -> 4,653,964, khoảng 1.68%). Đây không phải số tham số V5. Đã có kết quả ba tập đại diện nhưng chưa có đo GPU wall time hoặc bằng chứng thắng toàn bộ các điều kiện. Không suy ra cải thiện generalization từ chi phí tham số hay cơ chế centering.

<a id="gia-thuyet"></a>
## 8. Bài học từ đề xuất chưa kiểm chứng

Deep-research cũ đề xuất PRISM-Detect đầy đủ: typed graph, BPE alignment, learned edge reliability/fallback edges, semantic residual, contrastive/consistency/domain-adversarial losses và hierarchical readout. **Đó là proposal, không phải code/recipe V5, cũng không đồng nhất với PRISM-Lite đã gỡ.** Không giữ bảng “gain kỳ vọng” hoặc coi các khoảng accuracy mục tiêu là kết quả.

Các câu hỏi nghiên cứu còn hữu ích:

1. Cross-domain có thể chịu ảnh hưởng topic, lexical content, độ dài và calibration. Cần control/probe, không suy nguyên nhân duy nhất từ accuracy.
2. Replace/Delete có thể làm spaCy đổi head, relation, root và sentence boundary sau reparse; không mặc định mô tả là chỉ xóa cạnh của cây cũ. Muốn chứng minh parse drift phải đo trên cặp văn bản gốc/nhiễu có ánh xạ token phù hợp.
3. Hai lớp GCN không đủ bằng chứng để quy mọi suy giảm cho over-smoothing. Cần phép đo representation và ablation trực tiếp.
4. Learned edge gate không tự là confidence đã hiệu chuẩn của parser; gate lớn/nhỏ cũng không là causal proof.
5. Chuẩn hóa độ dài/gate/semantic fallback đều là giả thuyết cần kiểm tra. Can thiệp độ dài từng thử trong nhóm V3 hiệu chỉnh làm GPT sạch giảm 73.17 -> 68.63%, không hỗ trợ mọi cách length correction.

Giao thức hữu ích cho hướng mới: paired ablation chỉ đổi một yếu tố; giữ seed/split/protocol; validation nguồn không trùng train; báo recall hai lớp, AUC và accuracy; bootstrap cặp văn bản bên cạnh std giữa seed; kiểm tra length/topic confound khi có metadata. Tách thời gian build spaCy/RoBERTa khỏi thời gian classifier trên graph cache và thời gian end-to-end từ raw text. Không hứa tốc độ/accuracy trước benchmark.

LISA-GCN, PEARL và PRISM-Lite đã được gỡ khỏi code. Kết quả và kết luận được ghi ở [phần lịch sử thử nghiệm](#lich-su), không còn duy trì các hướng dẫn triển khai riêng.

<a id="tai-lap"></a>
## 9. Cách chạy và tái lập

Chạy từ thư mục gốc repo, bằng interpreter/môi trường PyTorch phù hợp thiết bị. Dùng [requirements-v3-eval.txt](../requirements-v3-eval.txt) cho stack hiện hành; không áp wheel PyTorch cũ trong requirements gốc lên Kaggle mới. Không tuyên bố hỗ trợ mọi Python/GPU chỉ từ hướng dẫn này.

```bash
python -m pip install -r requirements-v3-eval.txt torch-geometric pandas
python -m spacy download en_core_web_sm
```

### 9.1. V5 chính

```bash
python -m prdetect_v5 train --output output/v5/train --cache output/v5/train_cache
python -m prdetect_v5 evaluate --legacy-input result/v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip --head-input result/v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip --output output/v5/test --cache output/v5/test_cache --reference prdetect_v5/prdetect_reference.json
```

Chi tiết nạp RGM, chỉ train AFH, chọn seed, output và cache: [hướng dẫn module](../prdetect_v5/README.md). Kaggle dùng [notebook chính](../notebooks/kaggle/v5/14_v5_edge_twenty_main.ipynb); clone phải chứa code refactor đã cập nhật. Test build một nguồn graph, chạy các seed rồi giải phóng/xóa cache trước nguồn tiếp theo. Train chỉ build train/validation cần thiết. Số file cache không bảo đảm một mức dung lượng/RAM cố định.

### 9.2. Checkpoint V1_swap lịch sử

```bash
python evaluate_v3_quang.py inspect --checkpoint-dir model/V3_quang --seeds 2021 2022 2023 2024 2025 --struct-mode low
python evaluate_v3_quang.py run --checkpoint-dir model/V3_quang --seeds 2021 2022 2023 2024 2025 --suite full --batch-size 4 --struct-mode low --max-graphs 4 --work-dir result/v3/v1_swap/runs
```

Trên Kaggle thay checkpoint-dir bằng thư mục Input và work-dir bằng thư mục ghi được. `--device cpu` dùng khi không có GPU. File `.zip` của **một số checkpoint V3 cũ là file PyTorch**, không phải archive chứa cây thư mục như ZIP output V5; cần phân biệt định dạng thay vì giải nén mọi `.zip`.

Mode `low` là giả định tái lập nếu checkpoint không lưu; không đổi theo test. Runner có clean sanity check, không phải kiểm định thống kê hoặc lý do dò ngưỡng cho khớp báo cáo. `--force` chạy lại report nhưng không hợp thức hóa cache khác provenance. Dùng thư mục chạy riêng khi đổi checkpoint/môi trường.

Runbook cũ nói không có chiều GPT -> HC3 là thông tin đã lỗi thời: CLI hiện có `--train-domain gpt35`. Phải dùng checkpoint thực sự train trên GPT cùng metadata tương ứng, không chỉ đổi cờ cho checkpoint HC3.

### 9.3. Hiệu chỉnh V3 cũ và kiểm tra code

V3 calibration là protocol lịch sử, không thay ngưỡng V5 chính:

```bash
python calibrate_v3.py --help
python benchmark_v3_stability.py --help
python v3_a1_fusion.py predict --help
python -m pytest tests/test_v3_core.py tests/test_v4.py tests/test_v5.py -q
```

Artifact calibration dùng SHA checkpoint để ghép ngưỡng. Nguồn [data/README.md](../data/README.md) và [convert_datasets.py](../convert_datasets.py) vẫn hữu ích nếu chuyển dữ liệu mới, nhưng benchmark mới là setting riêng; không tự gộp vào Table 2/3/4 đã báo cáo.

<a id="bao-toan"></a>
## 10. Bảo toàn checkpoint và lịch sử dọn code

- Code V3 core giữ structural features, swap gốc, Pool3, EMA/lossaug; hook CMixStyle/ClassSwap/Restricted/CorrectedStruct và runner thử nghiệm riêng đã bỏ ở đợt cleanup trước.
- Gần đây bỏ code LISA-GCN/PEARL/PRISM-Lite cùng config, test và notebook riêng; không xóa dữ liệu/checkpoint/output đã có.
- Đợt dọn tiếp theo hợp nhất tài liệu của các hướng trên vào mục 6 trước khi gỡ mã và notebook các nhánh thử nghiệm không chọn. Các luồng V3/V4 baseline vẫn nạp checkpoint chuẩn; checkpoint có head hoặc message passing thử nghiệm đã ngừng cần revision lịch sử của chính lần chạy.
- Đổi module backbone sang [RGCNBackbone.py](../model/RGCNBackbone.py), cập nhật import và notebook; không đổi tên key state_dict, nhãn, relation ID, graph schema hoặc quy tắc embedding của checkpoint.
- V5 vẫn tái sử dụng thành phần chung từ V3; không xóa file chỉ vì tên còn chứa `v3`.
- Checkpoint/head phải ghép đúng seed, revision encoder và SHA liên kết; không tráo Raw/EMA. Cache cần đúng source hash, parser/vocabulary/embedding recipe.
- Audit cũ nói môi trường chưa có PyTorch/NumPy **không còn phản ánh workspace hiện tại**. Lần kiểm tra sau đổi tên backbone/gỡ ba hướng nghiên cứu đã chạy 77 tests và 3 subtests đạt; đây là kiểm tra code, không phải train lại hoặc tái lập toàn bộ benchmark GPU. Việc hợp nhất tài liệu không tạo thêm kết quả model.

<a id="bao-cao-nguon"></a>
## 11. Xử lý chín báo cáo nguồn

Sau khi hợp nhất, xóa cả chín file cũ để chỉ có một bản nội dung trong nhóm này. Không tạo chín bản sao archive; lịch sử bản tracked còn trong Git. Tài liệu kiến trúc V5 và báo cáo kết quả V5 ngoài danh sách yêu cầu vẫn giữ riêng.

| Báo cáo nguồn đã thay thế | Nội dung giữ lại | Nội dung loại bỏ |
|---|---|---|
| BaoCao_V3_Baseline_CaiTien.md | Kiến trúc, mapping legacy, swap, bảng kết quả và giới hạn suy luận | Lặp kết luận, cách gọi V3 là cấu hình chính |
| Context_LichSuCaiTien_PRDetect.md | Các hướng đã thử, kết quả âm, khác biệt baseline/protocol | Link hỏng, yêu cầu gửi AI và mục tiêu đã lỗi thời |
| deep-research-report.md | Giả thuyết cần control và nguyên tắc đánh giá | Thiết kế PRISM dài, gain giả định, citation token không truy được và diễn giải thành bảo đảm |
| DuAn.md | Nền tảng PRDetect, phân biệt baseline, bản đồ code/dữ liệu | Trạng thái V3 Core cũ, số tốc độ không áp dụng V5, CLI/cấu hình chung chung cũ |
| Kaggle_V3_Quang_Table3_Table4.md | Cách nạp checkpoint, mode, cache và evaluator | Nhánh Git cố định cũ, link notebook/test đã bỏ, cell Kaggle trùng code |
| PRDetect_RGCN_v3_tong_hop.md | Sweep, selection policy, epoch/seed, mean/ensemble và quy ước std | Bản sao toàn bộ model/trainer, log pip/clone/epoch, dự đoán thời gian không còn áp dụng |
| V3_CORE_CLEANUP_AUDIT.md | Giới hạn tương thích checkpoint, phạm vi cleanup | Danh sách xóa dài và trạng thái môi trường/kiểm thử cũ |
| V3_OnDinhQuaSeed.md | Calibration, đối chứng GCN cùng calibration, nhóm seed riêng, router và artifact | CLI lặp, lẫn group run hoặc diễn giải SD kết hợp như hai nhánh đều đổi seed |
| V4_Edge_Covariance.md | Cơ chế, đối chứng, protocol và trạng thái chưa xác nhận | Tuyên bố mới/hiệu quả khi chưa có benchmark; không đưa vào V5 |

**Kết luận:** giá trị chính của bộ tài liệu là giữ dấu vết thí nghiệm và giúp tránh lặp lại các lỗi so sánh. Hướng vận hành hiện tại là V5 edge_twenty; kết quả V3/V4 và proposal không được biến thành bằng chứng cho một cấu hình V5 chưa chạy.
