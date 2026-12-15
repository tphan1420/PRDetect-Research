# Notebook V5

- [V5 edge_twenty](14_v5_edge_twenty_main.ipynb): train hoặc đánh giá cấu hình chính.
- [16A](16a_v5_gpt35_transfer_length_matched.ipynb) và [16B](16b_v5_raid_short_text.ipynb): đánh giá mở rộng bằng các checkpoint HC3, không huấn luyện lại.

**V5 Full** giữ cùng RGM **edge_twenty Raw + robust** như ablation **+ RGM**, thêm AFH và luật `min(zL,zA)`. Xem [kiến trúc](../../../docs/V5_Full_KienTruc.md) và [bảng chính](../../../result/v5/edge_twenty/reports/TongHop_KetQua_V5_HienTai.md).

Giữ notebook 13/14 cũ cục bộ để truy nguồn [checkpoint](../../../result/v5/edge_twenty/checkpoints/manifest.json), không đưa các cấu hình trong sweep vào bảng ablation chính. Các thử nghiệm không chọn đã gỡ khỏi luồng chạy; xem [lịch sử cải tiến](../../../docs/PRDetect_TongHop_NenTang_Va_LichSu.md#lich-su).
