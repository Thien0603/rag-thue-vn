"""Tiện ích chuẩn hóa văn bản tiếng Việt, tìm kiếm FTS5 an toàn và phân tích số tiền."""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Optional

# Bảng stop-words phổ biến tiếng Việt cho tìm kiếm từ khóa FTS5
# (Tránh bỏ các từ pháp lý quan trọng khi bỏ dấu như 'so' trong 'hồ sơ', 'tien' trong 'tiền chậm nộp', 'dieu' trong 'Điều')
VI_STOPWORDS = {
    "la", "gi", "cua", "cho", "voi", "nhu", "the", "nao", "khi", "co", "khong",
    "duoc", "phai", "cac", "nhung", "mot", "va", "hoac", "trong", "theo", "tu",
    "den", "tai", "ve", "neu", "thi", "hay", "toi", "ban", "anh", "chi", "ong",
    "ba", "em", "nay", "kia", "do", "day", "bi", "se", "da", "dang", "ma", "de",
    "nha", "nhe", "a", "ah", "oi", "bao", "nhieu", "lam", "sao",
    "ai", "dau", "xin", "hoi", "giup", "tinh",
}

UNIT_MULTIPLIER: dict[str, Decimal] = {
    "": Decimal("1"),
    "đ": Decimal("1"),
    "đồng": Decimal("1"),
    "dong": Decimal("1"),
    "vnd": Decimal("1"),
    "vnđ": Decimal("1"),
    "nghìn": Decimal("1000"),
    "nghin": Decimal("1000"),
    "ngàn": Decimal("1000"),
    "ngan": Decimal("1000"),
    "k": Decimal("1000"),
    "triệu": Decimal("1000000"),
    "trieu": Decimal("1000000"),
    "tr": Decimal("1000000"),
    "tỷ": Decimal("1000000000"),
    "ty": Decimal("1000000000"),
    "tỉ": Decimal("1000000000"),
    "ti": Decimal("1000000000"),
}


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa Unicode tiếng Việt về dạng NFC (tránh lỗi NFD từ macOS/PDF)."""
    if not text:
        return ""
    return unicodedata.normalize("NFC", text)


def strip_accents(text: str) -> str:
    """Loại bỏ dấu tiếng Việt (bao gồm đ/Đ -> d/D) để hỗ trợ tìm kiếm không dấu."""
    if not text:
        return ""
    text = normalize_nfc(text)
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def clean_text(text: str) -> str:
    """Làm sạch ký tự điều khiển, chuẩn hóa NFC và khoảng trắng."""
    if not text:
        return ""
    text = normalize_nfc(text).replace("\\n", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_inline(text: str) -> str:
    """Làm sạch về 1 dòng duy nhất."""
    return re.sub(r"\s+", " ", clean_text(text)).strip()


def normalize_for_hash(text: str) -> str:
    """Chuẩn hóa chuỗi để phát hiện chunk trùng lặp."""
    s = strip_accents(text).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def build_fts_query(query: str, max_terms: int = 14) -> str:
    """
    Chuyển câu hỏi tự nhiên thành truy vấn SQLite FTS5 an toàn (OR giữa các token đã lọc).
    Không bao giờ gây lỗi cú pháp FTS5 với dấu ngoặc, dấu nháy, *, -, /, :.
    """
    clean_q = strip_accents(query).lower()
    tokens = re.findall(r"[a-z0-9]+", clean_q)
    filtered: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok in VI_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        filtered.append(tok)
        if len(filtered) >= max_terms:
            break

    if not filtered:
        # Fallback giữ nguyên các token alphanumeric ngắn nếu lọc hết
        filtered = list(dict.fromkeys(t for t in tokens if t))[:8]
    if not filtered:
        return ""

    # Bao từng token trong dấu nháy kép để FTS5 xử lý an toàn tuyệt đối
    return " OR ".join(f'"{t}"' for t in filtered)


def extract_article_number(query: str) -> Optional[str]:
    """Trích xuất số hiệu Điều (VD: 'Điều 59') nếu có trong câu hỏi."""
    m = re.search(r"\b(?:điều|dieu)\s+(\d+[a-z]?)\b", query, re.IGNORECASE)
    return f"Điều {m.group(1)}" if m else None


def parse_vn_number(raw: str, unit: Optional[str] = None) -> Optional[Decimal]:
    """
    Chuyển chuỗi số kiểu Việt Nam thành Decimal chính xác.
    Hỗ trợ:
      - '1.5 tỷ' / '1,5 tỷ' -> 1_500_000_000
      - '500 triệu' / '120tr' -> 500_000_000 / 120_000_000
      - '100.000.000' -> 100_000_000
      - '100,000,000' -> 100_000_000
      - '15.500.000,5' -> 15_500_000.5
    """
    if not raw:
        return None
    s = raw.strip().replace(" ", "")
    unit_key = (unit or "").strip().lower()
    multiplier = UNIT_MULTIPLIER.get(unit_key, Decimal("1"))

    if "." in s and "," in s:
        # Dấu xuất hiện sau cùng là dấu thập phân
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        # Nhiều dấu chấm hoặc nhóm đúng 3 chữ số (vd: 500.000, 100.000.000) -> phân cách nghìn
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3):
            s = "".join(parts)
        # Nếu có đơn vị tỷ/triệu/nghìn (vd: '1.5 tỷ', '15.5 triệu') -> giữ làm dấu thập phân
        elif multiplier > Decimal("1"):
            pass
        elif len(parts) == 2 and len(parts[1]) == 3:
            s = "".join(parts)
    elif "," in s:
        parts = s.split(",")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and multiplier == Decimal("1")):
            s = "".join(parts)
        else:
            s = s.replace(",", ".")

    try:
        return Decimal(s) * multiplier
    except InvalidOperation:
        return None


def fmt_vn(value: int | float | Decimal) -> str:
    """Định dạng số nguyên theo chuẩn Việt Nam (dấu chấm phân cách nghìn)."""
    n = int(Decimal(str(value)).quantize(Decimal("1")))
    return f"{n:,}".replace(",", ".")


def fmt_percent(rate: Decimal | float) -> str:
    """Định dạng tỷ lệ thập phân thành phần trăm gọn gàng (0.0003 -> '0,03%', 0.1 -> '10%')."""
    pct = Decimal(str(rate)) * Decimal("100")
    s = f"{pct.normalize():f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace(".", ",") + "%"
