"""
Module đọc và cắt đoạn (chunking) cho tài liệu PDF / DOCX / TXT / MD tải lên từ giao diện Web.
- Giới hạn kích thước: tối đa 15 MB.
- Hỗ trợ đọc cả đoạn văn lẫn bảng biểu trong file Word (.docx).
- Chuẩn hóa Unicode NFC, nhận diện nhãn 'Điều X', khử trùng nội dung và bỏ đoạn quá ngắn.
"""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

from app.text_utils import clean_text, normalize_for_hash, normalize_nfc

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_CHUNK_CHARS = 1300
OVERLAP_CHARS = 150
MIN_CHUNK_CHARS = 45


def _extract_article_label(text: str) -> str:
    m = re.search(r"\b(Điều\s+\d+[a-z]?)\b", text, re.IGNORECASE)
    if m:
        raw = re.sub(r"\s+", " ", m.group(1)).strip()
        return "Điều " + raw.split(" ", 1)[1]
    return ""


def _split_text(text: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned] if len(cleaned) >= MIN_CHUNK_CHARS else []

    units = [u.strip() for u in re.split(r"\n+", cleaned) if u.strip()]
    if len(units) == 1:
        units = [s.strip() for s in re.split(r"(?<=[.;!?])\s+", cleaned) if s.strip()]

    chunks: list[str] = []
    cur = ""
    for unit in units:
        if len(unit) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            start = 0
            while start < len(unit):
                end = min(len(unit), start + max_chars)
                if end < len(unit):
                    sp = unit.rfind(" ", start + max_chars // 2, end)
                    if sp != -1:
                        end = sp
                piece = unit[start:end].strip()
                if len(piece) >= MIN_CHUNK_CHARS:
                    chunks.append(piece)
                start = max(end - overlap, start + 1)
                if end == len(unit):
                    break
            continue

        if cur and len(cur) + 1 + len(unit) > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:].strip() if len(cur) > overlap else cur
            sp = tail.find(" ")
            tail = tail[sp + 1 :].strip() if sp != -1 and len(tail) > 40 else tail
            cur = f"{tail}\n{unit}".strip()
        else:
            cur = f"{cur}\n{unit}".strip() if cur else unit

    if cur and len(cur) >= MIN_CHUNK_CHARS:
        chunks.append(cur)
    return chunks


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Trích xuất văn bản thuần từ bytes file tải lên."""
    if not data:
        raise ValueError("File tải lên đang rỗng.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Dung lượng file vượt giới hạn {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    ext = Path(filename).suffix.lower()
    if ext == ".doc":
        raise ValueError(
            "Chưa hỗ trợ định dạng Word nhị phân cũ (.doc). "
            "Vui lòng mở bằng Word và lưu lại thành .docx hoặc .pdf rồi tải lên."
        )
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Định dạng '{ext or 'không rõ'}' chưa được hỗ trợ. Chỉ chấp nhận: .pdf, .docx, .txt, .md."
        )

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(txt)
        full_text = "\n\n".join(pages)
        if not full_text.strip():
            raise ValueError(
                "Không trích xuất được chữ từ file PDF này (có thể là PDF dạng ảnh scan chưa OCR)."
            )
        return full_text

    if ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts: list[str] = []
        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        # Đọc cả bảng biểu (biểu thuế suất, mức phạt, danh mục...)
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                line = " | ".join(c for c in cells if c)
                if line:
                    parts.append(line)
        full_text = "\n".join(parts)
        if not full_text.strip():
            raise ValueError("File Word (.docx) không có nội dung văn bản.")
        return full_text

    # .txt / .md
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1258", errors="replace")


def chunk_document_text(full_text: str) -> list[dict[str, Any]]:
    """Tách văn bản pháp luật theo 'Điều X' (nếu có) và chia nhỏ an toàn, khử trùng lặp."""
    cleaned = clean_text(full_text)
    if not cleaned:
        return []

    sections = re.split(r"\n(?=(?:Điều|ĐIỀU)\s+\d+)", cleaned)
    seen: set[str] = set()
    results: list[dict[str, Any]] = []

    for sec in sections:
        art = _extract_article_label(sec[:100])
        for piece in _split_text(sec):
            h = hashlib.sha1(normalize_for_hash(piece).encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            results.append(
                {
                    "article": normalize_nfc(art),
                    "clause": "",
                    "point": "",
                    "text": normalize_nfc(piece),
                }
            )
    return results
