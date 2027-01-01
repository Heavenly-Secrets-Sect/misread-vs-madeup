# PREREG r2: bên trong model, thông tin đúng bị hỏng ở đâu

Ngày khóa: 2027-01-01, trước khi chạy `trace` trên model thật. Thay đổi sau đó ghi ở `DEVIATIONS.md`.

## Câu hỏi
Khi model viết sai giờ mở cửa dù bảng có ghi, nó hỏng ở bước nào?

1. Các head có nhìn vào ô đúng không?
2. Giá trị của ô có vào hidden state ở token quyết định không?
3. Giá trị đúng có từng dẫn trước rồi bị mất ở layer sau không?
4. Chặn đường từ ô đúng thì quyết định có đổi không?

## Quan sát trước khi khóa (chỉ từ dữ liệu, chưa chạy model)
Đọc tay các phát biểu sai của Mistral-7B cho thấy nhiều giờ sai lệch đúng +2 tiếng: bảng ghi 18:0, câu trả lời viết "8 PM". Model giữ chữ số cuối thay vì trừ 12. Ngoài ra có lỗi nhầm AM/PM và lỗi gộp ngày. Vì vậy lỗi được chia nhóm trước khi đo:

| Nhóm | Nghĩa | Số điểm đo |
|---|---|---|
| `copied` | lệch +2 tiếng, trùng với việc chép chữ số cuối | 29 |
| `ampm` | đúng giờ, sai buổi | 21 |
| `other` | giá trị sai khác | 22 |
| `merged` | giờ đúng với vài ngày được nhắc, sai với ngày còn lại | 96 |
| `right` | phát biểu đúng, làm đối chứng | 570 điểm từ 143 phát biểu |

Nhóm `ampm` có những bảng mà chính bảng có thể ghi nhầm buổi (đóng cửa lúc 2:0 sau khi mở lúc 10:30), nên chỉ báo cáo, không dùng để quyết định.

## Dữ liệu và model
RAGTruth, cùng commit với `PREREG.md`. Mistral-7B-Instruct, phiên bản chọn ở session thử. Chỉ phát lại câu đã viết; không train, không sinh câu mới. Hai phát biểu bị loại sau khi đọc tay vì bộ đọc hiểu sai ngày (`EXCLUDE` trong `trace.py`).

## Cách đo
- **Token quyết định:** token đầu tiên khác đi nếu viết lại giá trị đúng theo đúng kiểu viết của câu trả lời.
- **Lực kéo của ô:** độ dẫn của token đã viết (logit trừ trung bình mười chữ số) khi dùng bảng gốc, trừ độ dẫn khi riêng ô đó bị sửa sang một giờ khác. Giờ thay thế được chọn sao cho token quyết định phải đổi dù model đổi giờ hay chép chữ số.
- **Logit lens** ở từng layer cho giá trị đúng, giá trị sai và mười chữ số.
- **Attention** của từng head vào từng ô, ở token quyết định và ở các token trước đó trong câu.
- **Chặn attention** vào ô đúng từ token quyết định, từ phần câu trả lời, hoặc từ mọi token phía sau; đối chứng là chặn cùng số token ngay sau khối giờ.
- **Thay hidden state** ở token quyết định bằng bản lấy từ bảng đã sửa, từng layer một.
- Phần đóng góp trực tiếp của từng head và MLP vào khoảng cách giữa giá trị đúng và sai.

## Quy tắc đọc kết quả
CI 95% bootstrap theo tài liệu. Đối chứng lấy cùng loại (giờ mở hay đóng, có phải trừ 12 hay không).

- **R0, phép đo có dùng được không.** Ở phát biểu đúng, trung vị lực kéo và trung vị mức giảm khi chặn mọi đường đều phải có cận dưới trên 1 logit. Không đạt thì dừng, không đọc các mục sau.
- **R1, nhóm `copied`.** Một lỗi được coi là do ô đúng kéo ra khi lực kéo từ 25% trung vị của đối chứng. Từ 70% số lỗi trở lên: model đọc đúng ô nhưng chép thay vì đổi. Từ 30% trở xuống: bác bỏ. Ở giữa: không kết luận.
- **R2, nhóm `other`.** Cùng cách tính. Từ 30% trở xuống: lỗi không đến từ ô đúng.
- **R3, đã có rồi bị mất.** Giá trị thua ở cuối từng dẫn trước ít nhất 2 layer liền trong nửa sau. Chỉ kết luận khi tỷ lệ này ở lỗi cao hơn đối chứng ít nhất 20 điểm phần trăm và cận dưới trên 0. Đối chứng là các phát biểu đúng, nơi một giá trị sai dẫn trước rồi thua.
- **R4, không nhìn đúng chỗ.** Chọn 10 head nhìn ô đúng nhiều nhất trên một nửa số đối chứng, so trên nửa còn lại. Kết luận khi AUC (đối chứng nhìn nhiều hơn lỗi) từ 0,65 và cận dưới trên 0,5.
- **R5.** Chặn ở đâu, layer nào thì đổi kết quả. Chỉ mô tả.
- **R6, gộp ngày.** So mức tăng log p của câu khi sửa ngày lẻ cho khớp, với mức giảm ở phát biểu đúng khi làm một ngày thành lẻ. Trung vị từ 25% trở xuống: model không để ý ngày lẻ. Trên mức đó: có để ý nhưng vẫn gộp.

## Kết quả dẫn tới việc gì
- R1 đúng, R4 không đúng: lỗi ở bước biến đổi thông tin. Khi đó làm model chú ý vào tài liệu nhiều hơn được dự đoán là không giúp.
- R4 đúng, hoặc R2 không đến từ ô: lỗi ở bước tìm. Hướng can thiệp là attention head.
- R3 đúng: bị ghi đè. Hướng can thiệp là các layer sau.
- **Chỉ đi tiếp** với một loại lỗi khi có kết luận ở trên và loại lỗi đó còn xuất hiện ở ít nhất 5% câu greedy của Qwen3-8B hoặc Olmo-3-7B trong `r1`. Nếu chỉ Mistral-7B mắc thì đây là chuyện của model cũ.

## Giới hạn biết trước
- Mẫu lỗi nhỏ. Đây là bước tìm giả thuyết; kết luận phải lặp lại trên model khác.
- Logit lens ở layer đầu không đáng tin; chỉ dùng nửa sau.
- Một token sai có thể do sampling. Số lỗi mà chính model xếp giá trị đúng cao hơn được báo riêng.
- Chỉ có giờ mở cửa. Chưa nói được gì về tóm tắt hay QA.
