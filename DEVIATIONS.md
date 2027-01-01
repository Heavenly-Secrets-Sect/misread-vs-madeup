# DEVIATIONS

| Ngày | Thay đổi so với PREREG | Lý do | Ảnh hưởng lên kết luận |
|---|---|---|---|

Chưa có thay đổi nào.

## Việc PREREG để lại cho session thử (`ci-smoke-1`, 2027-01-01)

- **Phiên bản Mistral: v0.1.** Log-probability trung bình trên 60 câu là -0,514 với v0.1 và -1,199 với v0.2; v0.1 cao hơn ở cả 60 câu. Plan đã ghi sẵn v0.1 nên không phải đổi.
- Bốn việc chạy trọn trong 15 phút trên 2×T4 (torch 2.11.0, transformers 5.20.2). Không câu nào bị cắt, bản thay tài liệu khớp token ở cả 12 câu.
- Olmo-3-7B thường không nêu giờ cụ thể: bộ đọc chỉ thấy giờ ở 3/18 câu, so với 13/18 của Qwen3-8B. Tỷ lệ này phải báo kèm tỷ lệ lỗi.
