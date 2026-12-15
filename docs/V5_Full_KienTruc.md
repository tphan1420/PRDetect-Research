# Kiến trúc V5 Full cấu hình chính edge_twenty

**Cấu hình chính được người thực hiện chọn: V5 Full / edge_twenty.** Legacy dùng checkpoint **Raw + robust**, input dropout **0**, edge dropout **0,20**, hidden dropout **0,20**. Đóng băng Legacy rồi train Aligned head riêng. Full giữ luật `min(zL, zA)`, ngưỡng 0.

Pool_max, input_ten, projection_identity, reverse_edges và pool_mean được giữ làm đối chứng, không phải cấu hình mặc định. Chưa tích hợp tiền xử lý lặp từ, Adaptive Fusion, UFF hoặc backbone GCN vào V5 chính.

Trong bảng chính, **+ RGM** là ablation duy nhất: giữ nguyên RGM `edge_twenty` của **V5 Full**, bỏ AFH và luật min, dự đoán bằng zL. So sánh hai hàng này đo tác động của việc thêm AFH cùng luật fusion.

## Nguồn triển khai và kết quả

| Nội dung | Nguồn |
|---|---|
| Triển khai chính dùng chung train/test | [Module prdetect_v5](../prdetect_v5/README.md), [RGM + AFH](../prdetect_v5/models.py) |
| Điểm vào CLI | [python -m prdetect_v5](../prdetect_v5/__main__.py) |
| Notebook Kaggle cấu hình chính | [V5 edge_twenty](../notebooks/kaggle/v5/14_v5_edge_twenty_main.ipynb), gọi module thay vì chép lại model |
| Train Legacy và ablation | [Notebook 13](../notebooks/kaggle/v5/13_v5_legacy_component_ablation_hc3.ipynb) |
| Nạp Legacy, train Aligned và test Full | [Notebook 14](../notebooks/kaggle/v5/14_v5_full_six_legacy_configs_hc3.ipynb), chọn CONFIG_IDS = ['edge_twenty'] |
| Backbone RGCN và pool3 | [RGCNBackbone.py](../model/RGCNBackbone.py) |
| Trích embedding Aligned | [v3_a1_fusion.py](../v3_a1_fusion.py) |
| Kết quả V5 chính | [Tổng hợp hiện tại](../result/v5/edge_twenty/reports/TongHop_KetQua_V5_HienTai.md) |
| Đối chứng Full và Legacy | [Báo cáo 6 cấu hình](../result/v5/experiments/full_selected6/TongHop_V5_Full_vs_Legacy_6CauHinh.md) |

V5 ở đây dùng **một backbone RGCN Legacy và hai đầu phân loại**, không phải hai backbone độc lập của V4. Không đồng nhất với graph gate V5, dual-view trộn trước RGCN hoặc tên V5_both_nostruct trong sweep V3 lịch sử.

## Luồng tính toán

```mermaid
flowchart TD
    T[Văn bản gốc] --> P[spaCy: token và cây phụ thuộc]
    P --> LI[Lookup token ID kiểu Legacy]
    P --> AI[BPE và word_ids kiểu Aligned]
    LI --> RL[RoBERTa đóng băng: view Legacy]
    AI --> RA[Cùng trọng số RoBERTa: view Aligned]
    RL --> XL[Embedding Legacy 768 chiều]
    RA --> XA[Embedding Aligned 768 chiều]
    XL --> LP[Projection học được 768 sang 768, nhân 0.5]
    LP --> R[RGCN hai lớp, hidden 384]
    P --> ED[Cạnh token sang head, 60 relation]
    ED --> DROP[Edge dropout 0.20 chỉ khi train Legacy]
    DROP --> R
    R --> H[Trạng thái node hL: 384 chiều]
    H --> POOL[Pool3: mean, max, attention]
    POOL --> ZL[MLP Legacy: logit zL]
    H --> CAT[Ghép xA và hL: 1152 chiều mỗi node]
    XA --> CAT
    CAT --> AH[Aligned head theo node]
    AH --> MEAN[Mean pooling logit node: zA]
    ZL --> F[Full: min hai logit, ngưỡng 0]
    MEAN --> F
```

Cùng một bộ trọng số RoBERTa cố định tạo hai view theo hai cách token hóa/lấy feature; không phải hai encoder được fine-tune độc lập. Input dropout của cấu hình chính bằng 0. Edge/hidden dropout Legacy tắt khi train Aligned và khi test.

## Hai view và backbone

- Legacy lookup ID trực tiếp từ token spaCy bằng convert_tokens_to_ids, chunk tối đa 512 token; không thay thành BPE alignment. Cache embedding FP16, tính RGCN ở float.
- Aligned dùng tokenizer BPE, word_ids và trung bình subword về từ; cửa sổ chồng lấn stride 64. Hai view cùng số node và thứ tự từ.
- RoBERTa luôn eval, không được cập nhật. Revision: `e2da8e2f811d1448a5b465c236feacd80ffbac7b`.
- Cạnh có hướng **token → head**, 60 loại relation; không đảo hướng, không thêm cạnh ngược.
- Projection 768 → 768 không bias, khởi tạo identity rồi được học. Đầu vào backbone là `0.5 * projection(x_legacy)`.
- Hai lớp RGCN hidden 384, 12 basis, residual, LayerNorm, GELU; use_struct=False, use_gfeat=False.
- Readout **pool3** ghép mean, max và attention thành vector 1.152 chiều, rồi qua MLP tạo zL. Edge_twenty không dùng max-only readout hoặc projection identity đóng băng.

## Hyperparameter chính

| Thành phần | Giá trị |
|---|---|
| Legacy checkpoint | **Raw + robust** |
| Input / edge / hidden dropout Legacy | **0 / 0,20 / 0,20** |
| Legacy optimizer | AdamW, LR 3e-4, weight decay 0,01 |
| Legacy scheduler | Warmup 5% step rồi cosine; multiplier LR tối thiểu 0,05 |
| Legacy gradient clipping | Norm tối đa 1,0 |
| Legacy epoch / batch | 15 / 8 |
| Train loss hai giai đoạn | BCEWithLogits; trọng số mẫu AI 1,3, Human 1,0 |
| Aligned optimizer | AdamW, LR 1e-4, weight decay 0,01 |
| Aligned head dropout | 0,10 |
| Aligned epoch / batch | 15 / 8 |
| Aligned gradient clipping | Norm tối đa 1,0 |
| Seed đã đánh giá | 2020, 2022, 2024, 2025, 2026 |
| Full | Human khi cả zL và zA không âm |

Khi train Legacy, mỗi cạnh được giữ với xác suất **0,80**. Cạnh và relation dùng cùng mask; node giữ nguyên; tính lại chuẩn hóa theo destination/relation trên cạnh còn lại. Cùng mask dùng cho hai lớp RGCN. Phép biến đổi tự thân W0 vẫn hoạt động.

Notebook 13 có theo dõi EMA tối đa 0,998 để đối chứng. Nhưng **checkpoint chính dùng Raw**, không lấy EMA, không áp dụng EMA thêm khi nạp hoặc suy luận.

## Huấn luyện hai giai đoạn

### Giai đoạn 1 — Train Legacy

HC3 train sạch, không sửa text, không swap/mask. Chỉ projection, RGCN, pooling có tham số và MLP Legacy được cập nhật; RoBERTa đóng băng. Aligned head và luật Full chưa tham gia loss.

Chọn epoch của **Raw Legacy** bằng robust policy trên validation HC3 sạch đã loại trùng train/gộp trùng, cùng hai bản Repeat 25% tự tạo từ validation. Hai bản dùng seed 3101/3102, lặp token spaCy có is_alpha. Validation chạy eval, dropout tắt.

### Giai đoạn 2 — Train Aligned head

Nạp đúng checkpoint Raw Legacy theo seed/cấu hình; đóng băng toàn bộ Legacy bằng requires_grad=False và luôn eval. Tính hL trong no_grad. Ghép xA 768 chiều với hL 384 chiều, không đưa trực tiếp zL vào head.

```text
LayerNorm(1152)
→ Linear(1152,192)
→ GELU
→ Dropout(0.10)
→ Linear(192,1)
→ Mean pooling logit node
→ zA
```

Chỉ head được cập nhật trên train sạch. **Loss train dùng zA**, không backpropagate qua min hoặc Legacy. **Chọn epoch head theo validation Full min(zL,zA)**, không còn chọn bằng BCE riêng Aligned như recipe cũ.

Notebook 14 có thể cache hL FP32 trong RAM cho từng cặp cấu hình–seed để giảm tính toán; đó không phải thay đổi kiến trúc hoặc cập nhật Legacy. Mỗi checkpoint Legacy cần head riêng, không tái dùng head của cấu hình khác.

### Robust policy chung

1. Tối đa accuracy thấp nhất trong validation sạch và hai bản Repeat.
2. Nếu hòa, ưu tiên accuracy trung bình ba tập cao hơn.
3. Nếu vẫn hòa, ưu tiên BCE trung bình không trọng số nhỏ hơn.

Giai đoạn 1 tính điểm từ zL; giai đoạn 2 tính từ Full. Không dùng nhãn test chọn epoch. Validation đã dùng trong phát triển, không phải holdout độc lập mới.

## Suy luận và checkpoint

Tất cả module ở eval, mọi dropout tắt. Một backbone RGCN tạo hL và zL; Aligned head dùng xA + hL tạo zA. Full dùng `zFull = min(zL,zA)`, nhận Human khi zL >= 0 và zA >= 0; còn lại AI.

Aligned head vẫn phụ thuộc Legacy, không phải nhánh độc lập. Full − Aligned chỉ đánh giá thêm điều kiện zL; không loại Legacy khỏi zA. Full có thể cứu AI bị nhận nhầm Human nhưng cũng có thể mất Human, không bảo đảm hơn từng đầu ở mọi tập.

| Seed | Epoch Raw Legacy | Epoch Aligned |
|---:|---:|---:|
| 2020 | 13 | 3 |
| 2022 | 11 | 15 |
| 2024 | 9 | 8 |
| 2025 | 13 | 7 |
| 2026 | 11 | 6 |

- [ZIP checkpoint chính 5 seed](../result/v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip): RGM `edge_twenty/seed{seed}/raw_robust.pt` và AFH `edge_twenty/seed{seed}/aligned_head.pt`.
- [Manifest](../result/v5/edge_twenty/checkpoints/manifest.json) ghi nguồn từ notebook 13/14 và SHA-256 từng checkpoint.
- Xác nhận đúng cặp bằng head_index.json và recipe.legacy_sha256; không thay bằng ema_robust.pt hoặc checkpoint ai_heavier cũ.
- Legacy dùng schema projection.weight và lớp LegacyExperiment của ablation. Notebook 14 giữ đúng schema; không sửa tên key tùy ý để nạp nhầm lớp.
- Báo cáo mean/std giữa 5 seed, **không phải ensemble 5 model**.

## Kết quả cấu hình chính

Mean ± std mẫu 5 seed (%). Table 2/3 lấy trung bình 5 điều kiện trong từng seed; Table 4 chỉ 4 nhiễu, không tính Original.

| Phạm vi | PRDetect train lại | Legacy edge_twenty | Full edge_twenty |
|---|---:|---:|---:|
| Table 2 TB | 98,44 ± 0,48 | 98,59 ± 0,24 | **98,67 ± 0,26** |
| Table 3 TB | 68,58 ± 1,03 | 71,99 ± 3,49 | **80,93 ± 3,21** |
| Table 4 TB | 82,42 ± 1,48 | 90,96 ± 1,51 | **91,02 ± 1,46** |
| Repeat 25% | 97,36 ± 0,11 | 98,02 ± 0,40 | **98,14 ± 0,28** |

Full cao hơn PRDetect về mean accuracy ở 15 điều kiện báo cáo, tương ứng 14 nguồn vì HC3 Original lặp ở hai bảng. Không đồng nghĩa thắng mọi seed, có ý nghĩa thống kê hoặc tốt nhất mọi tiêu chí. Lợi ích thêm Aligned chủ yếu ở Table 3; phần lớn độ bền Table 4 đã có ở Legacy.

## Lịch sử và ablation

Các recipe input_drop/edge_drop/input_edge_drop trước đây được giữ là lịch sử, không gộp số liệu với edge_twenty. Xem [ablation Legacy](../result/v5/experiments/legacy_selection/TongHop_Ablation13_KetQuaHienCo.md) và [Full 6 cấu hình](../result/v5/experiments/full_selected6/TongHop_V5_Full_vs_Legacy_6CauHinh.md) để đối chiếu.

Chốt edge_twenty là quyết định của người thực hiện sau khi xem kết quả, không phải khẳng định nó thắng mọi tiêu chí. GCN, Adaptive Fusion, UFF và Repeat repair là các [thử nghiệm lịch sử đã ngừng](PRDetect_TongHop_NenTang_Va_LichSu.md#lich-su), không nằm trong pipeline [V5 chính](../prdetect_v5/README.md). Giữ notebook 13/14 để truy nguồn checkpoint; không thay recipe hay kết quả đã báo cáo.
