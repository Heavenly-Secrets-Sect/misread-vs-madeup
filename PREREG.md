# PREREG: lỗi viết sai và lỗi bịa thêm có cùng nguyên nhân không

Ngày khóa: 2027-01-01, trước khi chạy model nào trong repo này. Mọi thay đổi sau đó ghi ở `DEVIATIONS.md`.

## Câu hỏi
Khi trả lời theo một tài liệu, LLM mắc hai loại lỗi: viết sai điều tài liệu có nói (conflict) và thêm điều tài liệu không nói (baseless). Hai loại này có cùng nguyên nhân không?

- H1: cùng nguyên nhân. Tài liệu bị lấn át nên model ít dựa vào nó ở cả hai loại.
- H2: khác nhau. Lỗi bịa thêm không đến từ tài liệu. Lỗi viết sai có dựa vào tài liệu nhưng lấy nhầm chỗ.

## Dữ liệu
RAGTruth, commit `c103204b9ce28d6bbad859304bf30de72b8ed8fe` (MIT). Nhãn lỗi do người gán ở mức đoạn. Không dùng để train.

## Bước 1. Model hiện nay còn viết sai không (session 1, 2)
- Model chính Qwen3-8B (tắt thinking). Model phụ Olmo-3-7B-Instruct, chỉ để xem kết quả có riêng cho một họ model không.
- 360 bảng doanh nghiệp, 120 cho mỗi nhóm có 1, 2, 3+ mức giờ mở cửa khác nhau trong tuần. Bỏ bảng có `0:0-0:0` vì không rõ là đóng cửa hay mở 24 giờ. Prompt gốc của RAGTruth. Mỗi bảng một câu greedy và một câu temperature 0,7.
- Chấm: `hours.py` lọc, rồi đọc tay mọi câu bị đánh dấu. So với nhãn người, bộ lọc có recall 97,5% trên model mở và 93,0% trên GPT (66/71), nên tỷ lệ lỗi báo ra có thể hơi thấp hơn thật. Bộ lọc đọc không được giờ ở một phần câu; phải báo phần đó.
- Quyết định: dừng nếu ở câu greedy của Qwen3-8B, nhóm 2 mức giờ trở lên có dưới 5% câu sai sau khi đọc tay.

## Bước 2. Token sai có đến từ tài liệu không (session 3)
- Mistral-7B-Instruct, mọi câu trả lời có lỗi của nó trong RAGTruth. Phiên bản (v0.1 hay v0.2) chọn theo log-probability trung bình cao hơn trên 60 câu, đo ở session thử. RAGTruth không ghi phiên bản.
- Đưa lại câu trả lời vào model (teacher forcing) với tài liệu gốc và với hai tài liệu khác cùng task.
- Mức giảm của một chữ = log p khi có tài liệu gốc trừ trung bình log p khi có tài liệu khác. Mức giảm của một đoạn = trung bình trên các chữ mang nội dung (bỏ từ chức năng, danh sách trong `replay.py`).
- **Thước chính:** P(mức giảm của đoạn viết sai > mức giảm của đoạn bịa thêm), tính riêng QA, Summary, Data2txt; CI 95% bootstrap theo tài liệu. Một task đạt khi giá trị từ 0,65 và cận dưới trên 0,5.
- **Quyết định:** đi tiếp nếu ít nhất 2/3 task đạt. Nếu không, bỏ H2.
- Kiểm thêm, không dùng để quyết định: chỉnh theo loại chữ, chữ có trong tài liệu hay không, vị trí trong câu trả lời; chỉ chữ nội dung đầu tiên; chỉ đoạn có chữ không nằm trong tài liệu; bỏ đoạn `due_to_null` và `implicit_true`; chỉ câu có cả hai loại lỗi.
- Đo phụ: tỷ lệ chữ sai là lựa chọn số một của model (phần còn lại có thể do sampling); attention vào prompt theo layer và head. Attention chỉ để khoanh vùng, không dùng làm bằng chứng nhân quả.

## Giới hạn biết trước
- Đoạn viết sai theo định nghĩa nói về nội dung có trong tài liệu, nên khác biệt một phần là hiển nhiên. Nếu khác biệt mất sau khi chỉnh theo "chữ có trong tài liệu" thì phải nói rõ là H2 chưa được chứng minh.
- Đổi cả tài liệu chỉ cho biết có dựa vào tài liệu, không cho biết lấy từ chỗ nào. Xóa đúng giờ của từng ngày là bước sau.
- Nhãn người có bỏ sót. Mistral-7B là model cũ.
