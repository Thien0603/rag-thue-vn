"""
Bộ sinh câu trả lời đa chế độ (Multi-backend Answer Generator):
  1. extractive     (mặc định): Trích xuất câu/điều khoản sát nhất từ RAG, không cần GPU, <100ms, <350MB RAM.
  2. openai_compat  (tùy chọn): Gọi 1 lần tới OpenAI-compatible API (Ollama / Gemini / OpenAI / Groq).
                                Tự động fallback an toàn về extractive nếu lỗi mạng/API key.
  3. local_qwen_lora(tùy chọn): Lazy-load Qwen2.5-3B-Instruct + LoRA đã sao chép (cần torch/transformers/peft).
"""
from __future__ import annotations

import re
import threading
from typing import Any, Optional

import httpx

from app.calculator import CalculationResult
from app.config import settings
from app.router import extract_info_subquery, split_multi_intent_query
from app.text_utils import clean_text, strip_accents

SYSTEM_PROMPT_RAG = """Bạn là Trợ lý Pháp lý – Thuế Việt Nam chuyên nghiệp.
Hãy trả lời câu hỏi dựa STRICTLY trên ngữ cảnh pháp luật được cung cấp dưới đây.
Quy tắc:
1. Trình bày tiếng Việt rõ ràng, có cấu trúc (gạch đầu dòng nếu có nhiều ý).
2. Nêu chính xác số liệu, thuế suất, thời hạn, mức phạt từ ngữ cảnh; ghi rõ hiệu lực nếu là quy định mới 2025-2026.
3. Cuối câu trả lời, trích dẫn ngắn gọn mục **Căn cứ pháp lý:** (tên văn bản, Điều/Khoản).
4. Không bịa đặt điều luật không có trong ngữ cảnh."""


def _format_citation(src: dict[str, Any]) -> str:
    parts = [src.get("law_title") or src.get("source") or "Văn bản pháp luật"]
    if src.get("article"):
        parts.append(src["article"])
    if src.get("clause"):
        parts.append(src["clause"])
    return " — ".join(parts)


def _format_calculation_markdown(calc: CalculationResult) -> str:
    if not calc.ok:
        return f"**Lưu ý tính toán:** {calc.error}"

    lines = [
        f"### Kết quả tính toán ({calc.tax_type})",
        f"**{calc.summary}**",
        "",
        "**Công thức áp dụng:**",
    ]
    for f in calc.formulas:
        lines.append(f"- {f}")

    lines.append("")
    lines.append("**Chi tiết từng bước:**")
    for s in calc.steps:
        lines.append(f"- {s}")

    if calc.warnings:
        lines.append("")
        for w in calc.warnings:
            lines.append(f"> **Lưu ý:** {w}")

    if calc.legal_ref:
        lines.append("")
        lines.append(f"**Căn cứ pháp lý:** {calc.legal_ref}")
    return "\n".join(lines)


def _select_best_excerpt(query: str, text: str, max_chars: int = 700) -> str:
    """Chọn phần đoạn trích sát câu hỏi nhất, tránh cắt cụt giữa câu."""
    cleaned = clean_text(text)
    if len(cleaned) <= max_chars:
        return cleaned

    q_words = set(w for w in strip_accents(query).lower().split() if len(w) >= 2)
    paragraphs = [p.strip() for p in re.split(r"\n+", cleaned) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [s.strip() for s in re.split(r"(?<=[.;!?])\s+", cleaned) if s.strip()]

    scored: list[tuple[float, int, str]] = []
    for idx, p in enumerate(paragraphs):
        pw = set(strip_accents(p).lower().split())
        overlap = len(q_words & pw)
        # Ưu tiên câu chứa số liệu/tỷ lệ/thời hạn
        bonus = 1.5 if re.search(r"(\d+\s*%|\d+\s*ng[aà]y|\d+[.,]?\d*\s*(tri[eệ]u|t[yỷ]))", p, re.IGNORECASE) else 0.0
        scored.append((overlap + bonus, idx, p))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_indices: list[int] = []
    total_len = 0
    for _, idx, p in scored:
        if total_len + len(p) > max_chars and chosen_indices:
            break
        chosen_indices.append(idx)
        total_len += len(p) + 1
        if len(chosen_indices) >= 5:
            break

    chosen_indices.sort()
    excerpt = "\n".join(paragraphs[i] for i in chosen_indices)
    if len(excerpt) > max_chars + 120:
        excerpt = excerpt[:max_chars].rsplit(" ", 1)[0] + "..."
    return excerpt


def _extractive_answer(query: str, contexts: list[dict[str, Any]]) -> str:
    """Tổng hợp câu trả lời rõ ràng từ top contexts mà không cần gọi LLM."""
    if not contexts:
        return (
            "Không tìm thấy thông tin phù hợp trong kho dữ liệu văn bản thuế hiện có. "
            "Bạn có thể thử diễn đạt lại câu hỏi rõ hơn (ví dụ nêu rõ loại thuế GTGT, TNDN, TNCN, Quản lý thuế)."
        )

    sub_queries = split_multi_intent_query(query)
    lines: list[str] = []

    if len(sub_queries) > 1 and len(contexts) >= 2:
        lines.append("**Tổng hợp quy định theo từng nội dung câu hỏi:**")
        used_ids: set[int] = set()
        for idx, sq in enumerate(sub_queries, start=1):
            sq_words = set(w for w in strip_accents(sq).lower().split() if len(w) >= 2)
            best_ctx = max(
                contexts,
                key=lambda c: (
                    0 if c["chunk_id"] in used_ids else 1,
                    len(sq_words & set(strip_accents(c["text"]).lower().split())),
                    c["score"],
                ),
            )
            used_ids.add(best_ctx["chunk_id"])
            excerpt = _select_best_excerpt(sq, best_ctx["text"], max_chars=520)
            lines.append(f"\n**{idx}. Liên quan đến: _{sq}_**")
            lines.append(excerpt)
            lines.append(f"*Nguồn: {_format_citation(best_ctx)}*")
    else:
        primary = contexts[0]
        lines.append("**Nội dung quy định phù hợp nhất:**")
        lines.append("")
        lines.append(_select_best_excerpt(query, primary["text"], max_chars=820))

        # Bổ sung 1 đoạn liên quan khác nếu khác văn bản/điều và đủ ngắn gọn
        if len(contexts) >= 2:
            secondary = contexts[1]
            if (secondary["doc_id"], secondary["article"]) != (primary["doc_id"], primary["article"]):
                lines.append("")
                lines.append("**Thông tin bổ sung liên quan:**")
                lines.append(_select_best_excerpt(query, secondary["text"], max_chars=420))

    # Liệt kê căn cứ pháp lý (khử trùng lặp)
    refs: list[str] = []
    seen_refs: set[str] = set()
    for c in contexts[:3]:
        r = _format_citation(c)
        if r not in seen_refs:
            seen_refs.add(r)
            refs.append(r)

    if refs:
        lines.append("")
        lines.append("**Căn cứ pháp lý:**")
        for r in refs:
            lines.append(f"- {r}")

    return "\n".join(lines)


class AnswerGenerator:
    def __init__(self) -> None:
        self._local_lock = threading.Lock()
        self._local_model: Any = None
        self._local_tokenizer: Any = None

    def _call_openai_compat(
        self,
        query: str,
        contexts: list[dict[str, Any]],
        api_base: str,
        api_key: str,
        model: str,
    ) -> str:
        ctx_blocks = []
        for i, c in enumerate(contexts[:4], start=1):
            ctx_blocks.append(f"[{i}] ({_format_citation(c)})\n{clean_text(c['text'])[:1100]}")
        context_str = "\n\n".join(ctx_blocks) if ctx_blocks else "(Không có ngữ cảnh)"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_RAG},
                {"role": "user", "content": f"NGỮ CẢNH PHÁP LUẬT:\n{context_str}\n\nCÂU HỎI: {query}"},
            ],
            "temperature": 0.1,
            "max_tokens": 700,
        }
        url = f"{api_base.rstrip('/')}/chat/completions"
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def _call_local_qwen(self, query: str, contexts: list[dict[str, Any]]) -> str:
        with self._local_lock:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if self._local_model is None:
                self._local_tokenizer = AutoTokenizer.from_pretrained(settings.local_llm_model_id)
                if device == "cuda":
                    bnb = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                    )
                    base = AutoModelForCausalLM.from_pretrained(
                        settings.local_llm_model_id,
                        quantization_config=bnb,
                        device_map="auto",
                    )
                else:
                    base = AutoModelForCausalLM.from_pretrained(
                        settings.local_llm_model_id,
                        torch_dtype=torch.float32,
                    ).to("cpu")

                if (settings.local_lora_path / "adapter_config.json").exists():
                    self._local_model = PeftModel.from_pretrained(base, str(settings.local_lora_path))
                else:
                    self._local_model = base

            ctx_str = "\n\n".join(
                f"- ({_format_citation(c)}): {clean_text(c['text'])[:700]}" for c in contexts[:3]
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_RAG},
                {"role": "user", "content": f"NGỮ CẢNH:\n{ctx_str}\n\nCÂU HỎI: {query}"},
            ]
            prompt = self._local_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._local_tokenizer([prompt], return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = self._local_model.generate(
                    **inputs, max_new_tokens=384, do_sample=False
                )
            gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
            answer = self._local_tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if device == "cuda":
                torch.cuda.empty_cache()
            return answer

    def generate(
        self,
        query: str,
        route: str,
        contexts: list[dict[str, Any]],
        calc_result: Optional[CalculationResult] = None,
        override: Optional[dict[str, str]] = None,
    ) -> tuple[str, str]:
        """Trả về (markdown_answer, actual_backend_used)."""
        if route == "GREETING":
            return (
                "Xin chào! Tôi là **Trợ lý Thuế Việt Nam**.\n"
                "Tôi có thể giúp bạn:\n"
                "- **Tra cứu quy định & văn bản pháp luật thuế** (GTGT, TNDN, TNCN, Quản lý thuế, Hóa đơn điện tử, cập nhật 2025–2026).\n"
                "- **Tính toán tự động** thuế GTGT, TNDN (15%/17%/20%), TNCN (quy định 2026 & trước 2026), tiền chậm nộp thuế (0,03%/ngày).\n\n"
                "Bạn hãy nhập câu hỏi thuế cần giải đáp nhé!",
                "rule",
            )

        if route == "OTHER":
            return (
                "Tôi là trợ lý chuyên về **Pháp luật & Tính toán Thuế Việt Nam**. "
                "Câu hỏi này nằm ngoài phạm vi hỗ trợ của tôi.\n\n"
                "Bạn có thể hỏi ví dụ: *\"Thuế suất TNDN phổ thông là bao nhiêu?\"*, "
                "*\"Hồ sơ khai thuế theo từng lần phát sinh gồm những gì?\"*, "
                "hoặc *\"Tính tiền chậm nộp thuế nợ 100 triệu trong 30 ngày.\"*",
                "rule",
            )

        backend = ((override or {}).get("backend") or settings.llm_backend).strip().lower()
        actual_backend = "extractive"
        text_answer = ""

        # Với CALC thuần, chỉ hiển thị bảng tính + căn cứ pháp lý cho gọn & chính xác
        if route == "CALC" and calc_result is not None and calc_result.ok:
            return _format_calculation_markdown(calc_result), "calculator"

        # Gọi backend LLM nếu người dùng cấu hình (chỉ 1 lần call duy nhất!)
        if backend == "openai_compat":
            api_base = (override or {}).get("api_base") or settings.llm_api_base
            api_key = (override or {}).get("api_key") or settings.llm_api_key
            model = (override or {}).get("model") or settings.llm_model
            try:
                text_answer = self._call_openai_compat(query, contexts, api_base, api_key, model)
                actual_backend = f"openai_compat ({model})"
            except Exception as exc:
                fallback = _extractive_answer(query, contexts)
                text_answer = (
                    f"{fallback}\n\n"
                    f"> *Ghi chú: Không kết nối được LLM API ({exc}), đã tự động chuyển sang chế độ trích xuất RAG trực tiếp.*"
                )
                actual_backend = "extractive (fallback)"
        elif backend == "local_qwen_lora":
            try:
                text_answer = self._call_local_qwen(query, contexts)
                actual_backend = "local_qwen_lora"
            except Exception as exc:
                fallback = _extractive_answer(query, contexts)
                text_answer = (
                    f"{fallback}\n\n"
                    f"> *Ghi chú: Không tải được Qwen2.5 + LoRA cục bộ ({exc}), đã tự động chuyển sang chế độ trích xuất RAG trực tiếp.*"
                )
                actual_backend = "extractive (fallback)"
        else:
            info_q = extract_info_subquery(query) if route == "HYBRID" else query
            text_answer = _extractive_answer(info_q, contexts)
            actual_backend = "extractive"

        # Gộp phần trả lời văn bản + phần tính toán (cho HYBRID hoặc CALC thiếu dữ kiện)
        if calc_result is not None:
            calc_md = _format_calculation_markdown(calc_result)
            if route == "HYBRID":
                return f"{text_answer}\n\n---\n\n{calc_md}", f"{actual_backend}+calculator"
            if route == "CALC" and not calc_result.ok:
                return f"{text_answer}\n\n---\n\n{calc_md}", f"{actual_backend}+calculator"

        return text_answer, actual_backend
