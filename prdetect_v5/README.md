# V5 chính: edge_twenty

Module này là điểm vào chính cho V5, thay cho việc sao chép định nghĩa model giữa các notebook. Giữ nguyên recipe đã chọn và tương thích checkpoint notebook 13/14; không tích hợp GCN, Adaptive Fusion, UFF, AFH không hL hoặc Repeat repair.

## Kiến trúc và recipe cố định

```text
RoBERTa đóng băng -> xLegacy -> projection * 0.5 -> RGM -> hL, zL
RoBERTa đóng băng -> xAligned + hL -> AFH -> zA
Full = min(zL, zA); Human nếu Full >= 0, ngược lại AI
```

- RGM: RGCN 2 lớp, hidden 384, 60 relation, cạnh token -> head, Pool3; input dropout 0, edge dropout 0.20, hidden dropout 0.20. Dùng **Raw + robust**, không dùng EMA.
- AFH: LayerNorm(1152) -> Linear(1152,192) -> GELU -> Dropout(0.10) -> Linear(192,1) -> mean pooling logit node.
- Giai đoạn 1: train RGM trên HC3 sạch, AdamW lr 3e-4, 15 epoch, batch 8, cosine/warmup 5%.
- Giai đoạn 2: đóng băng RGM, luôn eval, hL không gradient; chỉ train AFH bằng loss zA, AdamW lr 1e-4, 15 epoch, batch 8.
- Cả hai dùng weighted BCE (AI 1.3, Human 1), weight decay 0.01, clip gradient 1.
- Chọn epoch bằng validation sạch loại trùng và hai bản Repeat 25% seed 3101/3102: ưu tiên accuracy nhỏ nhất, rồi trung bình accuracy, rồi BCE nhỏ hơn. Giai đoạn 1 đánh giá zL; giai đoạn 2 đánh giá Full. Không chọn epoch bằng test.
- Seed mặc định: 2020, 2022, 2024, 2025, 2026. Báo cáo mean/std giữa seed, không ensemble.

Chi tiết: [kiến trúc V5](../docs/V5_Full_KienTruc.md).

## Cài đặt

Từ thư mục gốc repository, dùng môi trường có PyTorch phù hợp GPU:

```bash
python -m pip install -r requirements-v3-eval.txt torch-geometric pandas
python -m spacy download en_core_web_sm
python -m prdetect_v5 --help
```

Không dùng requirements gốc với wheel PyTorch cũ cho môi trường Kaggle mới. Dữ liệu HC3/benchmark nằm trong [data/](../data/) theo đường dẫn của [evaluate_v3_quang.py](../evaluate_v3_quang.py). RoBERTa dùng revision cố định trong [config.py](config.py), cần Internet hoặc Hugging Face cache đã có model.

## Train hai giai đoạn từ đầu

```bash
python -m prdetect_v5 train --output output/v5/train --cache output/v5/train_cache
```

Hoặc giữ RGM đã train, chỉ train lại AFH:

```bash
python -m prdetect_v5 train --legacy-input result/v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip --output output/v5/head_train --cache output/v5/train_cache
```

Thư mục output phải mới/rỗng để không ghi đè checkpoint. Có thể chọn một số seed bằng `--seeds 2020 2022`, hoặc giảm RAM cache hL bằng `--no-node-cache` (tính lại RGM, chậm hơn). Train chỉ build train và ba validation cần thiết, chưa build test. Chỉ giữ cache hL của một seed tại một thời điểm; graph cache do lần chạy quản lý được xóa khi kết thúc train. RAM vẫn phải đủ chứa graph train/validation; không có tuyên bố bảo đảm một mức RAM cụ thể.

## Test checkpoint có sẵn: đủ Table 2/3/4

```bash
python -m prdetect_v5 evaluate --legacy-input result/v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip --head-input result/v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip --output output/v5/test --cache output/v5/test_cache --reference prdetect_v5/prdetect_reference.json
```

Dùng cùng [ZIP 5 seed cấu hình chính](../result/v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip) ở cả hai cờ. Với checkpoint mới, truyền cùng thư mục train vào cả `--legacy-input` và `--head-input`. Input nhận **thư mục hoặc ZIP** chứa index; đọc đúng member, không giải nén toàn bộ ZIP. Loader kiểm tra SHA-256, cấu hình và liên kết AFH -> RGM, rồi load strict. Không thay Raw bằng EMA hoặc ghép head khác seed.

Quy ước báo cáo: **PRDetect train lại**, **+ RGM** (ablation duy nhất, dùng đầu ra RGM) và **V5 Full** (cùng RGM, thêm AFH và luật min). Đầu ra riêng AFH vẫn có thể được lưu để chẩn đoán, không phải một ablation chính thức. Xem [mục lục kết quả](../result/README.md).

Test build **một nguồn graph**, chạy lần lượt toàn bộ seed trên nguồn đó, rồi giải phóng graph và xóa cache trên đĩa trước nguồn tiếp theo. Có 15 điều kiện báo cáo / 14 nguồn duy nhất (HC3 Original dùng lại ở Table 2/4). Xuất riêng RGM (`legacy`), AFH có hL (`aligned`), Full; ngưỡng cố định 0.

Output:

- `seed*/predictions.json`: nhãn và ba logit, lưu sau mỗi nguồn/seed.
- `results_by_seed.csv`: accuracy, AUC, F1 Human, recall AI/Human từng điều kiện.
- `summary_metrics_percent.csv`: mean ± sample std từng điều kiện (%).
- `table_average_by_seed.csv`, `table_average_metrics_percent.csv`: trung bình từng bảng; Table 4 bỏ Original, sau đó tính std giữa seed.
- `manifest.json`: checkpoint và quy tắc đánh giá.

Tham chiếu PRDetect là accuracy từng seed từ notebook 14 lịch sử, kèm hash dataset; không có các metric khác của PRDetect trong file này. Bỏ `--reference` nếu chỉ muốn đánh giá V5. Không dùng số tham chiếu khi hash dữ liệu không khớp. Chạy lại test vào cùng output sẽ tính lại; chưa triển khai resume bỏ qua case đã hoàn tất.

## Benchmark mở rộng cho bài báo

- [Notebook 16A](../notebooks/kaggle/v5/16a_v5_gpt35_transfer_length_matched.ipynb): đánh giá HC3 → GPT-3.5-Mixed và các split length-matched. Không chạy lại Table 2 HC3; HC3 matched Original chỉ chạy khi có file gốc.
- [Notebook 16B](../notebooks/kaggle/v5/16b_v5_raid_short_text.ipynb): RAID subset và văn bản ngắn GPT-3.5-Mixed, tách file tác giả phát hành khỏi bin dựng đúng độ dài.
- Cả hai chỉ nạp checkpoint V5 và GCN đã train trên HC3 từ cùng bundle Kaggle hiện có. Không huấn luyện, không cần checkpoint GPT hoặc output notebook còn lại. Dùng [pipeline đánh giá mở rộng](extra_benchmarks.py), chỉ dựng graph theo lô trong RAM. Kết quả HC3 → GPT không đồng nhất với thiết lập GPT-trained của tác giả.

## Cấu trúc mã

Backbone dùng [RGCNBackbone.py](../model/RGCNBackbone.py); phép tính và key state_dict giữ nguyên. Các hướng không chọn đã được gỡ khỏi code chạy hiện tại và ghi lại trong [lịch sử cải tiến](../docs/PRDetect_TongHop_NenTang_Va_LichSu.md#lich-su).

| File | Trách nhiệm |
|---|---|
| [config.py](config.py) | Cấu hình chính, seed, revision RoBERTa |
| [models.py](models.py) | RGM, AFH, V5Full; không chứa nhánh thử nghiệm |
| [checkpoints.py](checkpoints.py) | ZIP/thư mục, kiểm tra hash và ghép checkpoint |
| [data.py](data.py) | Hai view embedding, validation, vòng đời graph cache |
| [training.py](training.py) | Hai giai đoạn train, robust selection, cache hL |
| [evaluation.py](evaluation.py) | Table 2/3/4, metric và mean/std |
| [__main__.py](__main__.py) | CLI train/evaluate |

[Notebook Kaggle chính](../notebooks/kaggle/v5/14_v5_edge_twenty_main.ipynb) chỉ gọi module này. [Notebook truy nguồn checkpoint](../notebooks/kaggle/v5/README.md) không nằm trên đường chạy chính. V5 tái sử dụng backbone/encoder của V3; V3/V4 baseline vẫn có luồng train/test riêng.

## Kiểm tra

```bash
python -m pytest tests/test_v5.py -q
```

Bao gồm train cả hai giai đoạn bằng graph nhỏ, cache hL, đóng băng RGM, đọc artifact và đối chiếu forward với notebook 14 trên checkpoint thật cả năm seed nếu fixture lịch sử có trên máy. Kiểm tra forward không thay thế chạy lại benchmark hoặc chứng minh train lại sẽ trùng điểm trên phần cứng/thư viện khác.
