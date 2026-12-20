"""
FastAPI Backend cho Hệ thống RAG Thuế Việt Nam v2.
- Tương thích ngược hoàn toàn với POST /chat (Flutter cũ).
- Cung cấp đầy đủ API hiện đại (/api/chat, /api/calculate, /api/documents, /api/health, /api/stats).
- Phục vụ trực tiếp giao diện Web tại http://localhost:8000 (không cần Node.js / Flutter).
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import psutil
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.calculator import (
    calculate_from_query,
    calculate_gtgt,
    calculate_late,
    calculate_tncn,
    calculate_tndn,
)
from app.config import settings
from app.generator import AnswerGenerator
from app.ingest import chunk_document_text, extract_text_from_bytes
from app.retriever import HybridRetriever
from app.router import extract_info_subquery, route_query

UPLOADS_DIR = settings.data_dir / "uploads"

retriever = HybridRetriever()
generator = AnswerGenerator()
_process = psutil.Process()
_started_at = time.time()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        retriever.load()
        stats = retriever.get_stats()
        print(
            f"[READY] RAG Thuế v2 đã nạp {stats['doc_count']} văn bản / "
            f"{stats['chunk_count']} chunks (vectors RAM: {stats['vectors_ram_mb']} MB, "
            f"backend: {settings.llm_backend})."
        )
    except Exception as exc:
        print(f"[WARN] Chưa nạp được index khi khởi động: {exc}")
    yield
    retriever.close()


app = FastAPI(
    title="RAG Thuế Việt Nam v2",
    description="Hệ thống tra cứu pháp luật thuế và tính toán thuế Việt Nam siêu nhẹ, chạy nhanh, độ tin cậy cao.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# Pydantic Schemas
# ==========================================
class LLMOverride(BaseModel):
    backend: Optional[str] = None  # extractive | openai_compat | local_qwen_lora
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)
    regime: Optional[str] = None  # None | "2026" | "legacy_2025"
    use_dense: bool = True
    llm_override: Optional[LLMOverride] = None


class CalculateRequest(BaseModel):
    tax_type: str = Field(..., description="GTGT | TNDN | TNCN | LATE")
    # GTGT
    revenue: Optional[float] = None
    vat_rate: Optional[float] = None
    vat_input: Optional[float] = 0
    # TNDN
    taxable_income: Optional[float] = None
    tax_rate: Optional[float] = None
    annual_revenue: Optional[float] = None
    # TNCN
    gross_income: Optional[float] = None
    regime: str = "2026"
    dependents: int = 0
    personal_deduction: Optional[float] = None
    insurance: float = 0
    deduct_mandatory_insurance: bool = False
    # LATE
    tax_amount: Optional[float] = None
    days_late: Optional[int] = None
    late_rate: Optional[float] = None


# ==========================================
# Core Chat Execution (offloaded to thread)
# ==========================================
def _process_chat_sync(req: ChatRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    decision = route_query(req.query)

    contexts: list[dict[str, Any]] = []
    calc_res = None

    if decision.route == "INFO":
        contexts = retriever.search(req.query, top_k=req.top_k, use_dense=req.use_dense)
    elif decision.route == "HYBRID":
        info_q = extract_info_subquery(req.query)
        contexts = retriever.search(info_q, top_k=req.top_k, use_dense=req.use_dense)
    elif decision.route == "CALC":
        # Lấy 1-2 ngữ cảnh để hiển thị nguồn căn cứ tham khảo
        contexts = retriever.search(req.query, top_k=2, use_dense=req.use_dense)

    if decision.route in {"CALC", "HYBRID"} and decision.tax_type:
        calc_res = calculate_from_query(req.query, decision.tax_type, regime_override=req.regime)

    override_dict = req.llm_override.model_dump(exclude_none=True) if req.llm_override else None
    answer, backend_used = generator.generate(
        query=req.query,
        route=decision.route,
        contexts=contexts,
        calc_result=calc_res,
        override=override_dict,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "answer": answer,
        "route": decision.route,
        "tax_type": decision.tax_type,
        "backend": backend_used,
        "latency_ms": latency_ms,
        "calculation": calc_res.to_dict() if calc_res else None,
        "sources": [
            {
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "law_title": c["law_title"],
                "source": c["source"],
                "category": c["category"],
                "year": c["year"],
                "article": c["article"],
                "clause": c["clause"],
                "score": c["score"],
                "text": c["text"],
            }
            for c in contexts
        ],
    }


# ==========================================
# Endpoints
# ==========================================
@app.post("/chat")
async def chat_legacy_compatible(req: ChatRequest) -> dict[str, Any]:
    """Giữ nguyên đường dẫn /chat tương thích ngược với giao diện Flutter cũ."""
    return await asyncio.to_thread(_process_chat_sync, req)


@app.post("/api/chat")
async def chat_api(req: ChatRequest) -> dict[str, Any]:
    return await asyncio.to_thread(_process_chat_sync, req)


@app.post("/api/calculate")
async def calculate_api(req: CalculateRequest) -> dict[str, Any]:
    t = req.tax_type.upper().strip()
    if t == "GTGT":
        if req.revenue is None:
            raise HTTPException(status_code=400, detail="Thiếu trường 'revenue' (doanh thu).")
        res = calculate_gtgt(
            revenue=req.revenue,
            vat_rate=req.vat_rate if req.vat_rate is not None else 0.10,
            vat_input=req.vat_input or 0,
        )
    elif t == "TNDN":
        if req.taxable_income is None:
            raise HTTPException(status_code=400, detail="Thiếu trường 'taxable_income' (thu nhập tính thuế).")
        res = calculate_tndn(
            taxable_income=req.taxable_income,
            tax_rate=req.tax_rate,
            annual_revenue=req.annual_revenue,
        )
    elif t == "TNCN":
        if req.gross_income is None:
            raise HTTPException(status_code=400, detail="Thiếu trường 'gross_income' (thu nhập chịu thuế).")
        res = calculate_tncn(
            gross_income=req.gross_income,
            regime=req.regime,
            dependents=req.dependents,
            personal_deduction=req.personal_deduction,
            insurance=req.insurance,
            deduct_mandatory_insurance=req.deduct_mandatory_insurance,
        )
    elif t == "LATE":
        if req.tax_amount is None or req.days_late is None:
            raise HTTPException(status_code=400, detail="Thiếu trường 'tax_amount' hoặc 'days_late'.")
        res = calculate_late(
            tax_amount=req.tax_amount,
            days_late=req.days_late,
            late_rate=req.late_rate if req.late_rate is not None else 0.0003,
        )
    else:
        raise HTTPException(status_code=400, detail=f"Loại thuế không hợp lệ: {req.tax_type}")
    return res.to_dict()


@app.get("/api/documents")
async def documents_api(
    q: str = Query(default=""),
    category: str = Query(default="ALL"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    if not retriever.loaded:
        raise HTTPException(status_code=503, detail="Index RAG chưa sẵn sàng.")
    return await asyncio.to_thread(retriever.list_documents, q, category, page, page_size)


@app.get("/api/documents/{doc_id}")
async def document_detail_api(doc_id: str, limit: int = Query(default=40, ge=1, le=120)) -> dict[str, Any]:
    if not retriever.loaded:
        raise HTTPException(status_code=503, detail="Index RAG chưa sẵn sàng.")
    data = await asyncio.to_thread(retriever.get_document_chunks, doc_id, limit)
    if not data:
        raise HTTPException(status_code=404, detail="Không tìm thấy văn bản.")
    return data


@app.post("/api/documents/upload")
async def upload_document_api(
    file: UploadFile = File(...),
    law_title: str = Form(""),
    category: str = Form("OTHER"),
    year: str = Form("2026"),
    priority: int = Form(3),
) -> dict[str, Any]:
    if not retriever.loaded:
        raise HTTPException(status_code=503, detail="Index RAG chưa sẵn sàng.")

    raw_name = Path(file.filename or "tai_lieu.txt").name
    data = await file.read()
    try:
        full_text = await asyncio.to_thread(extract_text_from_bytes, raw_name, data)
        chunks_data = await asyncio.to_thread(chunk_document_text, full_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not chunks_data:
        raise HTTPException(status_code=400, detail="Không tách được đoạn văn bản nào đủ dài từ file tải lên.")

    final_title = law_title.strip() or Path(raw_name).stem.replace("_", " ").replace("-", " ")
    safe_prio = min(max(int(priority), 1), 3)
    try:
        res = await asyncio.to_thread(
            retriever.ingest_document,
            final_title,
            raw_name,
            category,
            year.strip() or "2026",
            safe_prio,
            f"Tài liệu do người dùng tải lên ({raw_name}).",
            chunks_data,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi nạp tài liệu vào chỉ mục: {exc}") from exc

    # Lưu bản gốc gọn gàng trong data/uploads/<doc_id>_<filename>
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = UPLOADS_DIR / f"{res['doc_id']}_{raw_name}"
    save_path.write_bytes(data)

    return {"ok": True, **res}


@app.delete("/api/documents/{doc_id}")
async def delete_document_api(doc_id: str) -> dict[str, Any]:
    if not retriever.loaded:
        raise HTTPException(status_code=503, detail="Index RAG chưa sẵn sàng.")
    try:
        res = await asyncio.to_thread(retriever.delete_uploaded_document, doc_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Dọn luôn bản file gốc trong data/uploads/ nếu tồn tại
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.glob(f"{doc_id}_*"):
            try:
                p.unlink()
            except OSError:
                pass
    return {"ok": True, **res}


@app.get("/api/health")
async def health_api() -> dict[str, Any]:
    ram_mb = round(_process.memory_info().rss / (1024 * 1024), 1)
    stats = retriever.get_stats() if retriever.loaded else {"doc_count": 0, "chunk_count": 0}
    return {
        "status": "ok" if retriever.loaded else "degraded",
        "ram_mb": ram_mb,
        "uptime_sec": round(time.time() - _started_at, 1),
        "backend": settings.llm_backend,
        "index_loaded": retriever.loaded,
        "dense_enabled": settings.enable_dense and retriever._vectors is not None,
        "doc_count": stats["doc_count"],
        "chunk_count": stats["chunk_count"],
        "embed_model": stats.get("embed_model", settings.embed_model_name),
    }


@app.get("/api/stats")
async def stats_api() -> dict[str, Any]:
    ram_mb = round(_process.memory_info().rss / (1024 * 1024), 1)
    stats = retriever.get_stats() if retriever.loaded else {}
    return {
        "process_ram_mb": ram_mb,
        "backend": settings.llm_backend,
        "uptime_sec": round(time.time() - _started_at, 1),
        **stats,
    }


# ==========================================
# Static Web UI
# ==========================================
if settings.web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.web_dir)), name="static")


@app.get("/")
async def index_page():
    index_file = settings.web_dir / "index.html"
    if not index_file.exists():
        return {"message": "RAG Thuế Việt Nam v2 API đang chạy. Truy cập /docs để xem Swagger."}
    return FileResponse(str(index_file))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=False)
