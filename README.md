# RAG Chatbot  — Pipeline / API / Evaluation

## What the system does
Hệ thống này là một **RAG (Retrieval-Augmented Generation)** chatbot chạy trên **LlamaIndex + OpenAI**, tối ưu cho dữ liệu đầu vào là **JSON có cấu trúc**. Chủ đề sử dụng là luật thuế tại Việt Nam

Có 3 phần chính:

1. **Indexing pipeline (`pipeline.py`)**
   - Đọc các file `.json` trong thư mục dữ liệu
   - Giới hạn độ dài chunk bằng `TokenTextSplitter`
   - Build `VectorStoreIndex` và persist ra `storage/`

2. **API server (`main.py`)**
   - Load index từ `storage/` vào cache
   - Expose endpoint SSE stream:
     - `POST /askbot/ask/chat`: chat engine

3. **Evaluation (`eval.py`)**
   - Chạy offline để đánh giá chất lượng RAG:
     - **Heuristic “source coverage”**: answer có “ăn” vào retrieved sources không
     - **LLM self-evaluation (optional)**: chấm điểm grounded/coverage/hallucination và liệt kê unsupported claims

---
## How to run

- Thiết lập biến `OPENAI_API_KEY`

```bash
export OPENAI_API_KEY=XXXXX
```

- Cài đặt các package

```bash
pip3 install -r requirements.txt
```

- Chuẩn bị data đưa vào folder data
- Chạy file pipeline.py
- Chạy file main.py để khởi động server
- Chạy file eval để đánh giá nếu cần

## Cách dùng

- Dùng API

```bash
curl -N -X POST "http://localhost:8000/askbot/ask/chat" -H "Content-Type: application/json" -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Câu hỏi ở đây"}]}'
```


## Tradeoff

- Chunking theo cấu trúc JSON: Nếu JSON quá dài hoặc cấu trúc không đồng đều, vẫn cần thao tác để tránh node quá lớn
- VectorStoreIndex: Nếu dữ liệu lớn, nên cân nhắc external vector DB / caching retrieval
- SSE Streaming: Đây là “pseudo-stream” (split words) chứ không phải token-level stream thực sự từ model.
- Evaluation: LLM self-eval có thể bias theo prompt/model; cần set temperature thấp và bắt trả JSON.
