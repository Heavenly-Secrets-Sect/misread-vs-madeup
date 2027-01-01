# misread-vs-madeup

Khi trả lời theo tài liệu, LLM có lúc viết sai điều tài liệu có nói, có lúc thêm điều tài liệu không nói. Repo này đo xem hai loại lỗi có cùng nguyên nhân không. Đang ở mức pilot, chưa có kết quả.

- `PREREG.md`: câu hỏi, cách đo và điều kiện dừng, khóa trước khi chạy. `DEVIATIONS.md`: thay đổi sau đó.
- `PREREG-r2.md`: vòng r2, lần theo ô đúng của bảng bên trong model (attention, logit lens, chặn attention, thay hidden state). Code ở `src/mvm/trace.py`, `claims_at.py`; phân tích ở `scripts/analyze_trace.py`.
- `src/mvm/hours.py`: đọc giờ mở cửa trong câu trả lời và so với bảng gốc. `generate.py`: bước 1. `replay.py`: bước 2.
- `scripts/analyze_generate.py`, `scripts/analyze_replay.py`: phân tích, viết trước khi có kết quả.
- `experiments/run_plan.json`, `experiments/smoke_plan.json`: việc của từng session.

Kiểm thử trên CPU (tải SmolLM2-135M-Instruct và RAGTruth ở lần đầu):

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python torch transformers==4.56.2 accelerate numpy jinja2 pytest
    .venv/bin/python -m pytest -q

Chạy trên Kaggle qua bot `message-talisman`: release tag `ci-smoke-<n>` chạy bản thử, tag `r1` chạy plan chính, tag `r2` chạy `experiments/trace_plan.json`. Pre-release chỉ diễn tập. Mỗi release cần một commit mới.

Dữ liệu: [RAGTruth](https://github.com/ParticleMedia/RAGTruth) (MIT), tải lúc chạy theo commit cố định.
