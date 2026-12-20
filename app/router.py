"""
Bộ định tuyến câu hỏi dựa trên luật & regex (<1ms, không tốn cuộc gọi LLM).
Phân loại thành:
  - GREETING: lời chào ngắn
  - OTHER   : ngoài phạm vi luật thuế
  - INFO    : chỉ hỏi quy định, thủ tục, hồ sơ, thời hạn, mức thuế suất
  - CALC    : chỉ yêu cầu tính toán số tiền thuế
  - HYBRID  : vừa hỏi quy định/thuế suất/tỷ lệ vừa yêu cầu tính toán cụ thể
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from app.text_utils import strip_accents

GREETING_PATTERNS = re.compile(
    r"^(xin\s*chao|chao(\s+ban|\s+em|\s+anh|\s+chi|\s+ad|\s+bot)?|hello|hi|hey|alo|cam\s*on|thank(s|\s+you)?)\s*[!.?]*$",
    re.IGNORECASE,
)

# Từ khóa mạnh khẳng định câu hỏi thuộc phạm vi thuế / kế toán / pháp luật liên quan
TAX_DOMAIN_KEYWORDS = [
    "thue", "gtgt", "vat", "tndn", "tncn", "ttdb", "mon bai", "hoa don",
    "hddt", "ke khai", "khai thue", "quyet toan", "ho so khai", "nop thue",
    "cham nop", "tien phat", "phat thue", "cuong che", "khieu nai", "kiem tra thue",
    "thanh tra thue", "ma so thue", "mst", "giam tru gia canh", "nguoi phu thuoc",
    "ho kinh doanh", "ca nhan kinh doanh", "thue khoan", "thue suat", "khau tru",
    "hoan thue", "mien thue", "giam thue", "uu dai thue", "chi phi duoc tru",
    "thu nhap chiu thue", "thu nhap tinh thue", "loi nhuan chiu thue", "doanh thu chiu thue",
    "co quan thue", "tong cuc thue", "cuc thue", "chi cuc thue", "nguoi nop thue",
    "luat quan ly thue", "nghi dinh 125", "nghi dinh 70", "thong tu 80", "thong tu 40",
    "nghi quyet 110", "nghi quyet 198", "48/2024", "67/2025", "109/2025", "38/2019",
    "to khai", "tien luong", "tien cong", "luy tien", "xuat khau", "nhap khau",
    "thu nhap khac", "an dinh thue", "gia han nop thue", "bao mat thong tin",
    "nghia vu thue", "vi pham hanh chinh", "khoan thue", "no thue",
]

# Từ khóa ngoài phạm vi (nấu ăn, code, thời tiết, giải trí...)
OUT_OF_DOMAIN_KEYWORDS = [
    "nau an", "cach nau", "mon an", "cong thuc nau", "suon xao", "pha ca phe",
    "thoi tiet", "du bao thoi tiet", "bong da", "xem phim", "nghe nhac", "bai hat",
    "lap trinh", "viet code", "python", "javascript", "java ", "c++", "flutter",
    "tinh yeu", "tinh cam", "boi toan", "tu vi", "choi game", "du lich", "khach san",
    "giai phuong trinh", "ke chuyen", "lam tho", "dich tieng anh", "mua dien thoai",
]

# Dấu hiệu yêu cầu tính toán
CALC_ACTION_PATTERNS = re.compile(
    r"\b(tinh(\s+toan|\s+so|\s+giup|\s+thu|\s+cho)?|bang\s+bao\s+nhieu|phai\s+nop\s+bao\s+nhieu|"
    r"tong\s+so\s+tien|so\s+thue\s+phai\s+nop|tinh\s+tien\s+phat|tinh\s+tien\s+cham\s+nop)\b",
    re.IGNORECASE,
)

# Dấu hiệu có số liệu tiền / ngày / phần trăm thực tế trong câu hỏi
HAS_NUMERIC_DATA = re.compile(
    r"(\d+(?:[.,]\d+)*\s*(ty|ti|trieu|tr|nghin|ngan|dong|vnd|ngay|%))",
    re.IGNORECASE,
)

# Dấu hiệu hỏi quy định / lý thuyết / pháp lý (dùng để nhận diện HYBRID)
INFO_QUESTION_PATTERNS = re.compile(
    r"(la\s+bao\s+nhieu|duoc\s+quy\s+dinh|quy\s+dinh\s+(nhu\s+the\s+nao|ra\s+sao|la\s+gi)|"
    r"gom\s+nhung\s+gi|bao\s+gom\s+nhung|la\s+gi\b|la\s+khi\s+nao|co\s+phai\s+nop|"
    r"thoi\s+han\s+nop|dieu\s+kien|doi\s+tuong|nguyen\s+tac|quyen\s+va\s+nghia\s+vu|"
    r"nhu\s+the\s+nao|tai\s+sao|o\s+dau|can\s+cu|luat\s+nao|thue\s+suat\s+.*\s+la\s+bao\s+nhieu|"
    r"ty\s+le\s+.*\s+(la\s+bao\s+nhieu|quy\s+dinh)|muc\s+giam\s+tru\s+.*\s+la\s+bao\s+nhieu)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    route: str  # GREETING | OTHER | INFO | CALC | HYBRID
    tax_type: Optional[str] = None  # GTGT | TNDN | TNCN | LATE | None
    confidence: float = 1.0
    reason: str = ""


def classify_tax_type(query: str) -> Optional[str]:
    """Xác định loại phép tính thuế từ câu hỏi."""
    q = strip_accents(query).lower()

    if any(k in q for k in ["cham nop", "no thue", "qua han", "tien phat cham"]):
        return "LATE"
    if any(k in q for k in ["tncn", "thu nhap ca nhan", "tien luong", "tien cong", "giam tru gia canh", "nguoi phu thuoc"]):
        return "TNCN"
    if any(k in q for k in ["tndn", "thu nhap doanh nghiep", "loi nhuan chiu thue", "loi nhuan truoc thue", "lai rong"]):
        return "TNDN"
    if any(k in q for k in ["gtgt", "gia tri gia tang", "vat", "dau vao", "dau ra", "khau tru"]):
        return "GTGT"
    return None


def route_query(query: str) -> RouteDecision:
    """Phân loại câu hỏi người dùng trong < 1ms."""
    raw = (query or "").strip()
    if not raw:
        return RouteDecision(route="OTHER", confidence=1.0, reason="Câu hỏi rỗng")

    q = strip_accents(raw).lower()

    if GREETING_PATTERNS.match(q):
        return RouteDecision(route="GREETING", confidence=1.0, reason="Lời chào")

    has_tax_kw = any(kw in q for kw in TAX_DOMAIN_KEYWORDS)
    has_out_kw = any(kw in q for kw in OUT_OF_DOMAIN_KEYWORDS)

    # Nếu không có bất kỳ từ khóa thuế nào và có từ khóa ngoài lề -> OTHER
    if not has_tax_kw:
        if has_out_kw:
            return RouteDecision(route="OTHER", confidence=0.98, reason="Chủ đề ngoài phạm vi thuế")
        # Nếu câu rất ngắn hoặc không có liên hệ pháp lý/số tiền thuế -> OTHER
        if not HAS_NUMERIC_DATA.search(q) and not any(
            k in q for k in ["luat", "nghi dinh", "thong tu", "dieu ", "khoan ", "phap luat", "ho so", "thu tuc", "doanh nghiep", "thu nhap"]
        ):
            return RouteDecision(route="OTHER", confidence=0.75, reason="Không tìm thấy từ khóa lĩnh vực thuế")

    has_calc_action = bool(CALC_ACTION_PATTERNS.search(q))
    has_numbers = bool(HAS_NUMERIC_DATA.search(q))
    has_info_q = bool(INFO_QUESTION_PATTERNS.search(q))
    tax_type = classify_tax_type(raw)

    # Chỉ hỏi lý thuyết / mức thuế suất chung, không có số liệu cụ thể để tính -> INFO
    if not has_numbers:
        return RouteDecision(route="INFO", tax_type=tax_type, confidence=0.92, reason="Câu hỏi tra cứu quy định (không có số liệu tính)")

    # Có số liệu VÀ có yêu cầu tính toán / loại thuế rõ ràng
    if (has_calc_action or (tax_type in {"GTGT", "TNDN", "TNCN", "LATE"} and ("bao nhieu" in q or "tinh" in q))) and tax_type:
        # Phân biệt HYBRID vs CALC: nếu có cả dấu hiệu hỏi quy định (vd: Câu 8 & Câu 9) hoặc >= 2 dấu '?'
        if has_info_q and not re.search(r"^(tinh\s+thue|tinh\s+tien)", q.strip()):
            return RouteDecision(route="HYBRID", tax_type=tax_type, confidence=0.95, reason="Vừa hỏi quy định vừa yêu cầu tính toán")
        return RouteDecision(route="CALC", tax_type=tax_type, confidence=0.95, reason="Yêu cầu tính toán thuế cụ thể")

    # Mặc định vẫn tra cứu RAG nếu có từ khóa thuế
    return RouteDecision(route="INFO", tax_type=tax_type, confidence=0.8, reason="Tra cứu thông tin pháp luật thuế")


QUESTION_CLAUSE_HINT = re.compile(
    r"(la\s+gi|la\s+bao\s+nhieu|khi\s+nao|nhu\s+the\s+nao|ra\s+sao|o\s+dau|"
    r"gom\s+nhung|bao\s+gom|co\s+phai|co\s+duoc|quyen\s+gi|nghia\s+vu\s+gi|"
    r"bao\s+lau|phan\s+tram|tinh\s+so\s+thue|tinh\s+tien|hay\s+tinh)",
    re.IGNORECASE,
)


def split_multi_intent_query(query: str) -> list[str]:
    """
    Chỉ tách câu hỏi ghép khi thực sự có >= 2 mệnh đề câu hỏi độc lập.
    Tránh tách sai các cụm từ như 'khai và nộp', 'giảm trừ gia cảnh và biểu thuế'.
    """
    q = query.strip()
    # Ưu tiên tách theo dấu '?' hoặc ';'
    sent_parts = [p.strip(" ?.,;") for p in re.split(r"[?;]\s+", q) if len(p.strip(" ?.,;")) >= 16]
    if len(sent_parts) >= 2:
        q_only = [p for p in sent_parts if QUESTION_CLAUSE_HINT.search(strip_accents(p).lower())]
        if q_only:
            return q_only[:3]
        return sent_parts[:3]

    # Chỉ tách theo ' và ' khi cả hai vế đều có dấu hiệu hỏi độc lập
    and_parts = [p.strip(" ?.,;") for p in re.split(r"\s+(?:và|đồng thời)\s+", q, flags=re.IGNORECASE)]
    if len(and_parts) >= 2:
        valid = [p for p in and_parts if len(p) >= 20 and QUESTION_CLAUSE_HINT.search(strip_accents(p).lower())]
        if len(valid) >= 2:
            return valid[:3]

    return [q]


def extract_info_subquery(query: str) -> str:
    """Với câu HYBRID (vừa hỏi luật vừa tính toán), chỉ lấy phần câu hỏi quy định để truy xuất RAG chính xác."""
    parts = [p.strip() for p in re.split(r"(?<=[?.!])\s+", query.strip()) if p.strip()]
    if len(parts) <= 1:
        return query
    info_parts = [p for p in parts if QUESTION_CLAUSE_HINT.search(strip_accents(p).lower()) and not re.search(r"^(tinh\s+|toi\s+no\s+|gia\s+su\s+)", strip_accents(p).lower())]
    if info_parts:
        return " ".join(info_parts)
    return parts[0]
