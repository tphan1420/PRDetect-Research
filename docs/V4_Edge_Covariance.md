# V4 EdgeCov: tương tác hai đầu cạnh sau khi loại nền theo quan hệ

Trạng thái: **thử nghiệm kiến trúc, chưa có kết quả HC3/GPT/perturbation xác nhận cải thiện**.
V4 mặc định vẫn là RGCN EMA × A1, struct=0, training swap=none, pool3.

## Giả thuyết nghiên cứu

RGCN hiện tại truyền `W_r h_j` từ từ phụ thuộc sang từ đầu. Thông điệp có thể mang cả thông tin cách sử dụng quan hệ và đặc trưng từ vựng/nội dung của miền HC3. Giả thuyết cần kiểm tra: **tương tác giữa hai đầu cạnh, sau khi loại phần nền riêng của từng quan hệ trong văn bản, bổ sung tín hiệu có khả năng chuyển miền tốt hơn**. Chưa có bằng chứng từ kết quả hiện tại chứng minh việc phụ thuộc từ vựng là nguyên nhân duy nhất gây suy giảm.

EdgeCov bổ sung một đường thông tin nhỏ trong mỗi lớp RGCN; không thêm bộ phân loại độc lập. Hai nhánh phân loại cuối vẫn là RGCN EMA và A1. RGCN, kể cả module mới và MLP, được học từ đầu; RoBERTa đóng băng; A1 cùng seed được nạp lại.

## Công thức thực hiện

Với nhóm cạnh không phải self-loop có cùng quan hệ `r` trong **một văn bản** `g`, đặt `n = |E_gr|`. Chiếu hai đầu mỗi cạnh `j → i` xuống `k=32` chiều:

```
u_e = P h_j                 v_e = Q h_i
a_e = (u_e - mean_gr(u)) / sqrt(mean_gr((u - mean_gr(u))²) + eps)
b_e = (v_e - mean_gr(v)) / sqrt(mean_gr((v - mean_gr(v))²) + eps)
c_e = (n - 1)/(n + 4) · (a_e ⊙ b_e)
t_i = mean_{e: dst(e)=i}(w_relation(e) ⊙ c_e)
delta_i = 0.25 · tanh(gain) · tanh(W_out t_i)
```

`delta_i` được cộng vào thông điệp RGCN trước LayerNorm/GELU/residual. Giữ nguyên self transform, các ma trận RGCN, pool3 và MLP. `P, Q, w, W_out, gain` được học bằng **BCE phân loại trên dữ liệu sạch**, không có loss phụ hay teacher. `gain=0` khi khởi tạo nên mô hình khởi đầu cho cùng kết quả với RGCN thường khi dùng cùng seed. Điều này **không đảm bảo hai mô hình cho cùng điểm sau train**.

Thống kê thực hiện bằng float32 và độc lập theo văn bản, không dùng nhãn hoặc thống kê của các văn bản khác trong batch. Nhóm một cạnh và self-loop không tạo phần bổ sung; hệ số `(n-1)/(n+4)` giảm ảnh hưởng nhóm ít cạnh. Giới hạn `tanh` chặn biên độ phần cộng tại mỗi chiều, không phải chứng nhận chống nhiễu.

Hai tính chất có thể kiểm tra trực tiếp:

1. Trong **module bổ sung tại một lớp**, cộng cùng một vector vào mọi `h` trong văn bản không đổi `c_e`: dịch chuyển bị phép trừ trung bình loại bỏ. Không suy rộng thành bất biến của toàn bộ mô hình, RoBERTa, hay mọi phép thay từ.
2. Nếu hoán vị ngẫu nhiên đầu nhận giữa các cạnh cùng nhóm, kỳ vọng trung bình tích đã chuẩn hóa là 0 vì hai dãy đều có trung bình 0. Không cần sinh đồ thị hoán vị lúc train/inference. Đây là tính chất của thống kê tương tác trước phép biến đổi phi tuyến cuối.

Nếu quan hệ chỉ xuất hiện một lần hoặc nhiều cạnh cùng một đầu nhận, phần tương tác có thể bằng 0; đường RGCN gốc vẫn hoạt động. Các phép sửa văn bản có thể làm đổi cả embedding và parse, nên cơ chế này không bất biến với Replace/Delete/Insert.

## Khác các thử nghiệm đã làm

| Thử nghiệm | Khác biệt của EdgeCov |
|---|---|
| Relation Response | Một lượt RGCN; thống kê trực tiếp trên cạnh gốc, không chạy cặp graph gốc/đổi quan hệ rồi so chênh lệch embedding. |
| Evidence Erasure | Giữ pool3 và MLP; không xóa vùng bằng chứng hoặc thêm worst-region loss. |
| Decision Transport / Augment | Train mới trên HC3 sạch; không teacher, không fine-tune bằng văn bản Replace/Delete/Insert. |
| Struct features | Không bật lại bộ đặc trưng depth/children/distance; module xử lý tương tác giữa embedding hai đầu cạnh. |

Dropout, input dropout và edge dropout 0.1 là regularization có sẵn của V4 và được giữ cho cả đối chứng. Chỉ một lượt RGCN cho mỗi microbatch; không xây thêm graph, không chạy thêm RoBERTa và không train lại A1 trong notebook mới.

## Phạm vi novelty

Đây là đề xuất **relation-conditioned endpoint interaction trong message passing cho bài toán phát hiện văn bản AI**, cần thực nghiệm và rà soát prior art sâu hơn trước khi tuyên bố mới. Không nhận covariance, bilinear interaction hoặc centering nói chung là phát minh mới:

- [Second-Order Pooling for Graph Neural Networks](https://arxiv.org/abs/2007.10467): đã dùng thống kê bậc hai cho graph pooling. Thiết kế ở đây đặt tương tác hai đầu cạnh theo quan hệ vào từng lớp truyền thông tin, giữ readout hiện tại.
- [GraphNormv2 / Residual Connections and Normalization Can Provably Prevent Oversmoothing in GNNs](https://arxiv.org/abs/2406.02997): đã nghiên cứu centering và nguy cơ mất tín hiệu khi chuẩn hóa GNN. EdgeCov giữ đường thông tin gốc và chỉ centering đường bổ sung; vẫn phải kiểm tra nguy cơ suy giảm.
- [PRDetect](https://aclanthology.org/2025.findings-naacl.464/): mốc đối chiếu của project. Việc khác kiến trúc tác giả không tự động đủ để khẳng định novelty hay khả năng được nhận bài.

## Protocol và cách chạy

Notebook: `notebooks/kaggle/v4/07_train_v4_edge_covariance_hc3.ipynb`.
Điền checkpoint `a1_seed{SEED}.pt`, chọn seed, giữ batch/microbatch giống baseline. Default: 10 epoch, 1/1, LR 5e-4, EMA decay 0.998, deterministic tắt. `MESSAGE_MODE` có ba giá trị:

| Mode | Mục đích |
|---|---|
| `edgecov` | Thử nghiệm chính: trừ trung bình, chuẩn hóa, tương tác đầu cạnh. |
| `standard` | V4 không thêm module, nhưng dùng cùng protocol validation sạch. |
| `uncentered` | Cùng số tham số và phép toán tương tác; bỏ trừ trung bình, dùng RMS của giá trị chưa trừ nền. Kiểm tra lợi ích của centering so với chỉ thêm capacity/tương tác. |

Notebook chỉ chọn checkpoint bằng **BCE HC3 validation sạch**, fusion dùng ngưỡng cố định 0.5. Không dùng ba test set, kể cả Table 2, để chọn epoch, gain, ngưỡng hay mode. Baseline V4 lịch sử chọn bằng clean + swap validation BCE; vì vậy cần đối chứng `standard` với protocol mới để tách ảnh hưởng của kiến trúc khỏi ảnh hưởng chọn checkpoint. CLI cũ giữ mặc định cũ, không âm thầm đổi protocol.

Checkpoint có tên `v4_edgecov_ema_seed{seed}.pt`; ablation dùng `v4_uncentered_ema_seed{seed}.pt`. Đối chứng chuẩn vẫn dùng `v4_ema_seed{seed}.pt`, nằm ở thư mục chạy riêng. Evaluator nạp đúng kiến trúc từ args trong checkpoint, kiểm tra hash/seed và ghép A1 cùng seed. Giữ toàn bộ các thư mục chạy riêng để tránh nạp nhầm checkpoint.

## Tiêu chí quyết định trước khi chạy

- Dùng ba tập đại diện để sàng lọc với cùng seed; báo cả EMA riêng và EMA × A1.
- Table 2 là điều kiện giữ chất lượng: muốn tuyên bố “giữ nguyên” thì báo chênh lệch theo seed và trung bình, không che giảm bằng cách lấy trung bình gộp ba table. Nếu chấp nhận biên suy giảm nhỏ, phải thống nhất biên đó trước khi xem kết quả.
- Chỉ coi là ứng viên cải tiến nếu kết quả GPT và Replace cùng khả quan, Table 2 đạt điều kiện bảo toàn đã chọn. Hoàn tất 5 seed và **toàn bộ điều kiện** Table 2/3/4 trước khi kết luận tổng quát hóa rộng; ba đại diện không đủ chứng minh tăng trên mọi tập.
- Ablation `standard`/`uncentered`/`edgecov`, cùng seed và protocol, giúp phân biệt tác dụng centering với thêm tham số. Không lựa chọn cấu hình theo từng test set.
- Xem `message_gains` trong lịch sử train để biết module có được sử dụng. Gain gần 0 hoặc không cải thiện là kết quả âm cần giữ lại, không tự diễn giải thành thành công.

Chi phí tham số mặc định tăng 76,994 trên encoder RGCN 2 lớp d=384, R=51 (từ 4,576,970 lên 4,653,964, tăng 1.68%). Chi phí phép nhân của module nhỏ hơn các phép biến đổi basis của RGCN, nhưng phép scatter/reduction có overhead. Chưa đo wall time trên Kaggle GPU; không suy ra số phút hay mức tăng accuracy từ số tham số.
