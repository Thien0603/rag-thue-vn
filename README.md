# RAG Thuế Việt Nam v2

Hệ thống **Tra cứu Pháp luật Thuế (RAG) & Tính toán Thuế Việt Nam** nhẹ, nhanh, hỗ trợ quy định mới 2025–2026:
- Tìm kiếm nhanh **SQLite FTS5** (BM25 có dấu + không dấu) trên **43 văn bản / 5.566 đoạn luật thuế** (cập nhật NQ 110/2025, Luật TNCN 109/2025, Luật GTGT 48/2024, Luật TNDN 67/2025, NQ 198/2025, NĐ 70/2025).
- Hỗ trợ tùy chọn **Hybrid ONNX (`ENABLE_DENSE=true`)** trên máy cá nhân và chế độ **siêu nhẹ 512 MB RAM (`ENABLE_DENSE=false`)** trên Render Free.
- Bộ máy tính thuế chính xác bằng `Decimal`: **GTGT**, **TNDN (15%/17%/20%)**, **TNCN (2026: 15,5tr/6,2tr, 5 bậc & trước 2026: 11tr/4,4tr, 7 bậc)**, **Tiền chậm nộp (0,03%/ngày)**.
- Tích hợp **Gemini 2.5 Flash API**, **Ollama cục bộ**, hoặc **Trích xuất RAG trực tiếp**.
- Hỗ trợ tải lên / xóa tài liệu `.pdf`, `.docx`, `.txt`, `.md` trực tiếp trên giao diện Web.
