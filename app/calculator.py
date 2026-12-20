"""
Bộ máy tính toán thuế Việt Nam chuẩn xác bằng Decimal.
Hỗ trợ:
  - GTGT (phương pháp khấu trừ: 0%, 5%, 8%, 10%, xử lý đầu vào > đầu ra)
  - TNDN (phổ thông 20% + ưu đãi theo Luật 67/2025/QH15: 15% cho DT <= 3 tỷ, 17% cho DT 3-50 tỷ)
  - TNCN (2 chế độ:
      * 2026      : NQ 110/2025 (15,5tr / 6,2tr) + Luật TNCN 109/2025 (biểu 5 bậc)
      * legacy_2025: NQ 954/2020 (11tr / 4,4tr) + biểu 7 bậc cũ
    Tự động nhận diện nếu người dùng ghi rõ mức giảm trừ 11 triệu hoặc 15,5 triệu!)
  - LATE (Tiền chậm nộp thuế theo Điều 59 Luật Quản lý thuế 38/2019/QH14: 0,03%/ngày)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Optional

from app.text_utils import fmt_percent, fmt_vn, parse_vn_number, strip_accents

# Biểu thuế lũy tiến từng phần TNCN mới (Luật 109/2025/QH15 - từ kỳ tính thuế 2026)
TNCN_BRACKETS_2026: list[tuple[Optional[int], Decimal]] = [
    (10_000_000, Decimal("0.05")),
    (30_000_000, Decimal("0.10")),
    (60_000_000, Decimal("0.20")),
    (100_000_000, Decimal("0.30")),
    (None, Decimal("0.35")),
]

# Biểu thuế lũy tiến từng phần TNCN cũ (đến hết kỳ tính thuế 2025)
TNCN_BRACKETS_LEGACY: list[tuple[Optional[int], Decimal]] = [
    (5_000_000, Decimal("0.05")),
    (10_000_000, Decimal("0.10")),
    (18_000_000, Decimal("0.15")),
    (32_000_000, Decimal("0.20")),
    (52_000_000, Decimal("0.25")),
    (80_000_000, Decimal("0.30")),
    (None, Decimal("0.35")),
]

NUM_RE = r"(\d+(?:[.,]\d+)*)\s*(tỷ|tỉ|ty|ti|triệu|trieu|tr|nghìn|nghin|ngàn|ngan|k|đồng|dong|vnđ|vnd|đ)?"


@dataclass
class CalculationResult:
    tax_type: str
    ok: bool
    summary: str = ""
    primary_amount: int = 0
    inputs: dict[str, Any] = field(default_factory=dict)
    formulas: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    breakdown: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    legal_ref: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tax_type": self.tax_type,
            "ok": self.ok,
            "summary": self.summary,
            "primary_amount": self.primary_amount,
            "inputs": self.inputs,
            "formulas": self.formulas,
            "steps": self.steps,
            "breakdown": self.breakdown,
            "warnings": self.warnings,
            "legal_ref": self.legal_ref,
            "error": self.error,
        }


def _round_vnd(val: Decimal) -> int:
    return int(val.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _extract_money_after(keywords: str, text: str) -> Optional[Decimal]:
    """Trích xuất số tiền ngay sau một từ khóa (tránh ăn nhầm % hoặc số ngày)."""
    pattern = re.compile(
        rf"(?:{keywords})[^0-9]{{0,40}}?{NUM_RE}(?!\s*%|\s*ng[aà]y|\s*ng[uư][oờ]i|\s*b[aậ]c)",
        re.IGNORECASE,
    )
    m = pattern.search(text)
    if not m:
        return None
    raw, unit = m.group(1), m.group(2)
    return parse_vn_number(raw, unit)


def _extract_rate(pattern: re.Pattern[str], text: str) -> Optional[Decimal]:
    m = pattern.search(text)
    if not m:
        return None
    val = parse_vn_number(m.group(1), None)
    if val is None:
        return None
    return val / Decimal("100")


def _extract_days(text: str) -> Optional[int]:
    m = re.search(r"(\d+)\s*ng[aà]y", text, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _extract_dependents(text: str) -> int:
    m = re.search(r"(\d+)\s*ng[uư][oờ]i\s*ph[uụ]\s*thu[oộ]c", text, re.IGNORECASE)
    return int(m.group(1)) if m else 0


# ==========================================
# CÁC HÀM TÍNH THUẾ CHUẨN XÁC
# ==========================================
def calculate_gtgt(
    revenue: Decimal | int | float,
    vat_rate: Decimal | float | None = None,
    vat_input: Decimal | int | float | None = None,
) -> CalculationResult:
    rev = Decimal(str(revenue))
    rate = Decimal(str(vat_rate)) if vat_rate is not None else Decimal("0.10")
    inp = Decimal(str(vat_input)) if vat_input is not None else Decimal("0")

    if rev < 0 or inp < 0 or rate < 0 or rate > Decimal("1"):
        return CalculationResult(tax_type="GTGT", ok=False, error="Giá trị doanh thu, thuế đầu vào hoặc thuế suất không hợp lệ.")

    vat_out = rev * rate
    net = vat_out - inp
    warnings: list[str] = []

    steps = [
        f"Thuế GTGT đầu ra = {fmt_vn(rev)} × {fmt_percent(rate)} = {fmt_vn(_round_vnd(vat_out))} đ",
    ]
    if inp > 0:
        steps.append(
            f"Chênh lệch (Đầu ra − Đầu vào) = {fmt_vn(_round_vnd(vat_out))} − {fmt_vn(_round_vnd(inp))} = {fmt_vn(_round_vnd(net))} đ"
        )
    else:
        steps.append(f"Thuế GTGT đầu vào được khấu trừ = 0 đ")

    if net < 0:
        credit = abs(_round_vnd(net))
        summary = f"Không phải nộp thuế GTGT trong kỳ (còn được khấu trừ chuyển kỳ sau: {fmt_vn(credit)} đ)"
        primary = 0
        warnings.append(f"Thuế đầu vào lớn hơn đầu ra nên được khấu trừ chuyển kỳ sau {fmt_vn(credit)} đ (hoặc hoàn thuế nếu đủ điều kiện).")
    else:
        primary = _round_vnd(net)
        summary = f"Thuế GTGT phải nộp: {fmt_vn(primary)} đ"

    return CalculationResult(
        tax_type="GTGT",
        ok=True,
        summary=summary,
        primary_amount=primary,
        inputs={"revenue": _round_vnd(rev), "vat_rate": float(rate), "vat_input": _round_vnd(inp)},
        formulas=[
            "Thuế GTGT đầu ra = Doanh thu (chưa gồm GTGT) × Thuế suất GTGT",
            "Thuế GTGT phải nộp = Thuế GTGT đầu ra − Thuế GTGT đầu vào được khấu trừ",
        ],
        steps=steps,
        warnings=warnings,
        legal_ref="Luật Thuế GTGT số 48/2024/QH15 (hiệu lực từ 01/07/2025)",
    )


def calculate_tndn(
    taxable_income: Decimal | int | float,
    tax_rate: Decimal | float | None = None,
    annual_revenue: Decimal | int | float | None = None,
) -> CalculationResult:
    inc = Decimal(str(taxable_income))
    if inc < 0:
        return CalculationResult(tax_type="TNDN", ok=False, error="Thu nhập tính thuế không được âm.")

    warnings: list[str] = []
    if tax_rate is not None:
        rate = Decimal(str(tax_rate))
    elif annual_revenue is not None:
        rev = Decimal(str(annual_revenue))
        if rev <= Decimal("3000000000"):
            rate = Decimal("0.15")
        elif rev <= Decimal("50000000000"):
            rate = Decimal("0.17")
        else:
            rate = Decimal("0.20")
    else:
        rate = Decimal("0.20")
        warnings.append(
            "Đang áp dụng thuế suất phổ thông 20%. Theo Luật Thuế TNDN 67/2025/QH15 (hiệu lực 01/10/2025), "
            "DN có doanh thu năm ≤ 3 tỷ áp dụng 15%, trên 3 tỷ đến 50 tỷ áp dụng 17%."
        )

    tax = _round_vnd(inc * rate)
    return CalculationResult(
        tax_type="TNDN",
        ok=True,
        summary=f"Thuế TNDN phải nộp: {fmt_vn(tax)} đ",
        primary_amount=tax,
        inputs={
            "taxable_income": _round_vnd(inc),
            "tax_rate": float(rate),
            "annual_revenue": _round_vnd(Decimal(str(annual_revenue))) if annual_revenue is not None else None,
        },
        formulas=["Thuế TNDN phải nộp = Thu nhập tính thuế × Thuế suất TNDN"],
        steps=[f"Thuế TNDN = {fmt_vn(inc)} × {fmt_percent(rate)} = {fmt_vn(tax)} đ"],
        warnings=warnings,
        legal_ref="Luật Thuế TNDN số 67/2025/QH15 (hiệu lực từ 01/10/2025)",
    )


def _compute_progressive(taxable: Decimal, brackets: list[tuple[Optional[int], Decimal]]) -> tuple[int, list[dict[str, Any]]]:
    remaining = taxable
    prev = Decimal("0")
    total_tax = Decimal("0")
    breakdown: list[dict[str, Any]] = []

    for level, (upper, rate) in enumerate(brackets, start=1):
        if remaining <= 0:
            break
        if upper is None:
            chunk = remaining
        else:
            width = Decimal(upper) - prev
            chunk = min(remaining, width)
        part_tax = chunk * rate
        breakdown.append(
            {
                "level": level,
                "from": _round_vnd(prev),
                "to": upper,
                "income": _round_vnd(chunk),
                "rate": float(rate),
                "rate_label": fmt_percent(rate),
                "tax": _round_vnd(part_tax),
            }
        )
        total_tax += part_tax
        remaining -= chunk
        if upper is not None:
            prev = Decimal(upper)

    return _round_vnd(total_tax), breakdown


def calculate_tncn(
    gross_income: Decimal | int | float,
    regime: str = "2026",
    dependents: int = 0,
    personal_deduction: Decimal | int | float | None = None,
    dependent_deduction_each: Decimal | int | float | None = None,
    insurance: Decimal | int | float = 0,
    deduct_mandatory_insurance: bool = False,
) -> CalculationResult:
    gross = Decimal(str(gross_income))
    if gross < 0 or dependents < 0:
        return CalculationResult(tax_type="TNCN", ok=False, error="Thu nhập hoặc số người phụ thuộc không hợp lệ.")

    use_legacy = regime == "legacy_2025"
    if personal_deduction is not None:
        pers_ded = Decimal(str(personal_deduction))
    else:
        pers_ded = Decimal("11000000") if use_legacy else Decimal("15500000")

    if dependent_deduction_each is not None:
        dep_each = Decimal(str(dependent_deduction_each))
    else:
        dep_each = Decimal("4400000") if use_legacy else Decimal("6200000")

    ins = Decimal(str(insurance))
    if ins == 0 and deduct_mandatory_insurance:
        # 10,5% bảo hiểm bắt buộc (BHXH 8% + BHYT 1,5% + BHTN 1%)
        ins = gross * Decimal("0.105")

    dep_total = dep_each * Decimal(dependents)
    taxable = max(Decimal("0"), gross - ins - pers_ded - dep_total)
    brackets = TNCN_BRACKETS_LEGACY if use_legacy else TNCN_BRACKETS_2026
    total_tax, breakdown = _compute_progressive(taxable, brackets)

    steps = [
        f"Thu nhập chịu thuế: {fmt_vn(gross)} đ",
    ]
    if ins > 0:
        steps.append(f"Trừ bảo hiểm bắt buộc: −{fmt_vn(ins)} đ")
    steps.append(f"Trừ giảm trừ bản thân: −{fmt_vn(pers_ded)} đ")
    if dependents > 0:
        steps.append(f"Trừ giảm trừ người phụ thuộc ({dependents} × {fmt_vn(dep_each)}): −{fmt_vn(dep_total)} đ")
    steps.append(f"Thu nhập tính thuế = {fmt_vn(taxable)} đ")
    if breakdown:
        for b in breakdown:
            steps.append(f"Bậc {b['level']}: {fmt_vn(b['income'])} × {b['rate_label']} = {fmt_vn(b['tax'])} đ")
    else:
        steps.append("Thu nhập tính thuế ≤ 0 → Không phát sinh thuế TNCN.")

    warnings: list[str] = []
    if use_legacy:
        # Gợi ý đối chiếu sang quy định 2026 để người dùng nắm thông tin mới nhất
        alt_taxable = max(Decimal("0"), gross - ins - Decimal("15500000") - Decimal("6200000") * Decimal(dependents))
        alt_tax, _ = _compute_progressive(alt_taxable, TNCN_BRACKETS_2026)
        warnings.append(
            f"Đang tính theo quy định cũ (giảm trừ {fmt_vn(pers_ded)} đ, biểu 7 bậc). "
            f"Nếu áp dụng quy định mới từ 01/01/2026 (NQ 110/2025: 15,5tr/6,2tr & Luật 109/2025: biểu 5 bậc), "
            f"số thuế tương ứng là {fmt_vn(alt_tax)} đ."
        )
        legal_ref = "NQ 954/2020/UBTVQH14 & Luật Thuế TNCN 04/2007/QH12 (áp dụng đến hết kỳ tính thuế 2025)"
    else:
        if not deduct_mandatory_insurance and ins == 0:
            warnings.append("Chưa trừ bảo hiểm bắt buộc (10,5%: BHXH 8%, BHYT 1,5%, BHTN 1%) vì đề bài không nêu.")
        legal_ref = "NQ 110/2025/UBTVQH15 (15,5tr / 6,2tr) & Luật Thuế TNCN 109/2025/QH15 (biểu 5 bậc từ 2026)"

    return CalculationResult(
        tax_type="TNCN",
        ok=True,
        summary=f"Thuế TNCN phải nộp: {fmt_vn(total_tax)} đ/tháng",
        primary_amount=total_tax,
        inputs={
            "gross_income": _round_vnd(gross),
            "regime": regime,
            "dependents": dependents,
            "personal_deduction": _round_vnd(pers_ded),
            "dependent_deduction_each": _round_vnd(dep_each),
            "insurance": _round_vnd(ins),
            "taxable_income": _round_vnd(taxable),
        },
        formulas=[
            "Thu nhập tính thuế = Thu nhập chịu thuế − Bảo hiểm bắt buộc − Giảm trừ gia cảnh",
            "Thuế TNCN = Tổng thuế từng phần theo biểu lũy tiến " + ("7 bậc (cũ)" if use_legacy else "5 bậc (2026)"),
        ],
        steps=steps,
        breakdown=breakdown,
        warnings=warnings,
        legal_ref=legal_ref,
    )


def calculate_late(
    tax_amount: Decimal | int | float,
    days_late: int,
    late_rate: Decimal | float | None = None,
) -> CalculationResult:
    amt = Decimal(str(tax_amount))
    days = int(days_late)
    rate = Decimal(str(late_rate)) if late_rate is not None else Decimal("0.0003")

    if amt < 0 or days < 0 or rate < 0:
        return CalculationResult(tax_type="LATE", ok=False, error="Số tiền thuế nợ, số ngày hoặc tỷ lệ chậm nộp không hợp lệ.")

    fee = _round_vnd(amt * rate * Decimal(days))
    return CalculationResult(
        tax_type="LATE",
        ok=True,
        summary=f"Tiền chậm nộp thuế: {fmt_vn(fee)} đ",
        primary_amount=fee,
        inputs={"tax_amount": _round_vnd(amt), "days_late": days, "late_rate": float(rate)},
        formulas=["Tiền chậm nộp = Số tiền thuế chậm nộp × Tỷ lệ chậm nộp/ngày × Số ngày chậm nộp"],
        steps=[
            f"Tiền chậm nộp = {fmt_vn(amt)} × {fmt_percent(rate)} × {days} ngày = {fmt_vn(fee)} đ",
            f"Tổng số tiền phải nộp (gốc + chậm nộp) = {fmt_vn(_round_vnd(amt) + fee)} đ",
        ],
        legal_ref="Điều 59 Luật Quản lý thuế số 38/2019/QH14 (0,03%/ngày)",
    )


# ==========================================
# TRÍCH XUẤT THAM SỐ TỪ CÂU HỎI TỰ NHIÊN
# ==========================================
def calculate_from_query(query: str, tax_type: str, regime_override: Optional[str] = None) -> CalculationResult:
    t = (tax_type or "").upper().strip()
    q_norm = strip_accents(query).lower()

    if t == "GTGT":
        rev = _extract_money_after(r"doanh\s*thu(?:\s*b[aá]n\s*h[aà]ng)?|b[aá]n\s*h[aà]ng|gi[aá]\s*tr[iị]", query)
        inp = _extract_money_after(r"[dđ][aầ]u\s*v[aà]o|kh[aấ]u\s*tr[uừ]", query)
        rate = _extract_rate(re.compile(r"thu[eế]\s*su[aấ]t(?:\s*gtgt|\s*vat)?\s*(?:l[aà]\s*)?(\d+(?:[.,]\d+)?)\s*%", re.IGNORECASE), query)
        if rate is None:
            rate = _extract_rate(re.compile(r"(\d+(?:[.,]\d+)?)\s*%"), query)
        if rev is None:
            return CalculationResult(tax_type="GTGT", ok=False, error="Không tìm thấy số tiền doanh thu trong câu hỏi.")
        return calculate_gtgt(revenue=rev, vat_rate=rate, vat_input=inp or 0)

    if t == "TNDN":
        inc = _extract_money_after(
            r"thu\s*nh[aậ]p\s*ch[iị]u\s*thu[eế]|thu\s*nh[aậ]p\s*t[ií]nh\s*thu[eế]|"
            r"l[oợ]i\s*nhu[aậ]n\s*(?:ch[iị]u\s*thu[eế]|tr[uư][oớ]c\s*thu[eế])|l[oợ]i\s*nhu[aậ]n|l[aã]i\s*r[oò]ng|l[aã]i",
            query,
        )
        rev = _extract_money_after(r"t[oổ]ng\s*doanh\s*thu|doanh\s*thu\s*n[aă]m", query)
        rate = _extract_rate(re.compile(r"thu[eế]\s*su[aấ]t(?:\s*tndn)?\s*(?:l[aà]\s*)?(\d+(?:[.,]\d+)?)\s*%", re.IGNORECASE), query)
        if inc is None:
            return CalculationResult(tax_type="TNDN", ok=False, error="Không tìm thấy số tiền lợi nhuận / thu nhập chịu thuế trong câu hỏi.")
        return calculate_tndn(taxable_income=inc, tax_rate=rate, annual_revenue=rev)

    if t == "TNCN":
        gross = _extract_money_after(r"thu\s*nh[aậ]p(?:\s*t[uừ]\s*ti[eề]n\s*l[uư][oơ]ng)?|ti[eề]n\s*l[uư][oơ]ng|l[uư][oơ]ng", query)
        pers_ded = _extract_money_after(r"gi[aả]m\s*tr[uừ](?:\s*gia\s*c[aả]nh)?(?:\s*cho\s*b[aả]n\s*th[aâ]n)?", query)
        ins = _extract_money_after(r"b[aả]o\s*hi[eể]m|bhxh", query) or Decimal("0")
        deps = _extract_dependents(query)

        if gross is None:
            return CalculationResult(tax_type="TNCN", ok=False, error="Không tìm thấy mức thu nhập / tiền lương trong câu hỏi.")

        # Xác định chế độ tính thuế TNCN:
        # Nếu câu hỏi ghi rõ giảm trừ 11 triệu hoặc nhắc năm 2025/cũ -> legacy_2025 để khớp đúng đề bài!
        if regime_override in {"2026", "legacy_2025"}:
            regime = regime_override
        elif pers_ded is not None and _round_vnd(pers_ded) == 11_000_000:
            regime = "legacy_2025"
        elif any(k in q_norm for k in ["quy dinh cu", "nam 2025", "7 bac", "11 trieu"]):
            regime = "legacy_2025"
        else:
            regime = "2026"

        return calculate_tncn(
            gross_income=gross,
            regime=regime,
            dependents=deps,
            personal_deduction=pers_ded,
            insurance=ins,
        )

    if t == "LATE":
        amt = _extract_money_after(
            r"s[oố]\s*ti[eề]n\s*thu[eế]\s*n[oợ]|s[oố]\s*ti[eề]n\s*n[oợ]|ti[eề]n\s*thu[eế]\s*n[oợ]|"
            r"n[oợ]|thu[eế]\s*ch[aậ]m\s*n[oộ]p|s[oố]\s*ti[eề]n",
            query,
        )
        days = _extract_days(query)
        rate = _extract_rate(re.compile(r"(\d+(?:[.,]\d+)?)\s*%\s*/\s*ng[aà]y", re.IGNORECASE), query)
        if amt is None or days is None:
            return CalculationResult(
                tax_type="LATE",
                ok=False,
                error="Vui lòng cung cấp đủ số tiền thuế nợ và số ngày chậm nộp (ví dụ: nợ 100 triệu, chậm 30 ngày).",
            )
        return calculate_late(tax_amount=amt, days_late=days, late_rate=rate)

    return CalculationResult(tax_type=t, ok=False, error=f"Chưa hỗ trợ loại tính thuế: {tax_type}")
