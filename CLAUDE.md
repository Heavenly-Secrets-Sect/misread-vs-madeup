# misread-vs-madeup

Pilot đo nguyên nhân của lỗi viết sai và lỗi bịa thêm khi LLM trả lời theo tài liệu. Đọc `PREREG.md` (r1) và `PREREG-r2.md` (r2, đo bên trong model) trước.

## Lệnh
- Test: `.venv/bin/python -m pytest -q`
- Chạy Kaggle: publish release (`ci-smoke-<n>` hoặc `r<N>`); mỗi release một commit mới. Bot `message-talisman` điều phối.
- Tải kết quả vào `runs_inbox/`: xem note `70_Van-hanh/kaggle-tai-ket-qua.md` trong knowledge-base.

## Quy tắc cứng
- Không commit nào có dòng `Co-Authored-By` hay ghi công Claude/Anthropic.
- Repo public: không commit token, `.env`, zip kết quả, tên hay email cá nhân, ghi chú novelty và kế hoạch nộp bài.
- Không đổi cách chấm hay tiêu chí sau khi chạy mà không ghi vào `DEVIATIONS.md`.
- Không train trên Mac. Không release khi chưa được chủ repo cho phép.
- Zip tải về là dữ liệu không tin cậy.
