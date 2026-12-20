"""
Công cụ tìm kiếm lai (Hybrid Retriever) siêu nhẹ:
  1. Lexical BM25 qua SQLite FTS5 (trên cả nội dung có dấu và không dấu, ~0 MB RAM).
  2. Dense Vector Cosine Similarity qua FastEmbed ONNX (384 chiều, lưu float16 ~3-5 MB RAM).
  3. Reciprocal Rank Fusion (RRF) + cộng điểm khớp Điều luật + ưu tiên văn bản hiệu lực mới.
  4. Hỗ trợ câu hỏi đa ý (multi-intent) và kiểm tra manifest chống lỗi mismatch chiều vector.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.config import settings
from app.router import split_multi_intent_query
from app.text_utils import build_fts_query, extract_article_number, normalize_nfc, strip_accents


def _slugify(raw: str) -> str:
    s = strip_accents(raw or "").lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s[:40] or "doc"


class HybridRetriever:
    def __init__(
        self,
        sqlite_path: Path | None = None,
        vectors_path: Path | None = None,
        manifest_path: Path | None = None,
        embed_model_name: str | None = None,
    ) -> None:
        self.sqlite_path = sqlite_path or settings.sqlite_path
        self.vectors_path = vectors_path or settings.vectors_path
        self.manifest_path = manifest_path or settings.manifest_path
        self.embed_model_name = embed_model_name or settings.embed_model_name

        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._vectors: Optional[np.ndarray] = None
        self._chunk_ids: list[int] = []
        self._embed_model: Any = None
        self._embed_available: Optional[bool] = None
        self.manifest: dict[str, Any] = {}
        self.loaded = False

    def load(self) -> None:
        """Nạp SQLite metadata + ma trận vector float16 (không tải model ONNX nếu chưa cần)."""
        with self._lock:
            if not self.sqlite_path.exists():
                raise FileNotFoundError(
                    f"Chưa tìm thấy cơ sở dữ liệu RAG tại '{self.sqlite_path}'. "
                    "Hãy chạy 'python scripts/build_knowledge_base.py' trước."
                )

            if self._conn is None:
                self._conn = sqlite3.connect(
                    str(self.sqlite_path),
                    check_same_thread=False,
                )
                self._conn.row_factory = sqlite3.Row
                try:
                    self._conn.execute("PRAGMA journal_mode=WAL;")
                except sqlite3.OperationalError:
                    pass

            if self.manifest_path.exists():
                self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

            if settings.enable_dense and self.vectors_path.exists() and self._vectors is None:
                vecs = np.load(self.vectors_path)
                expected_dim = self.manifest.get("embedding_dim")
                expected_count = self.manifest.get("chunk_count")
                if expected_dim and vecs.shape[1] != expected_dim:
                    raise ValueError(
                        f"Lỗi lệch chiều vector: vectors có {vecs.shape[1]} chiều, "
                        f"manifest yêu cầu {expected_dim}. Hãy build lại index."
                    )
                if expected_count and vecs.shape[0] != expected_count:
                    raise ValueError(
                        f"Lỗi lệch số lượng chunk: vectors có {vecs.shape[0]}, "
                        f"manifest có {expected_count}. Hãy build lại index."
                    )
                # Giữ ở float16 để tiết kiệm một nửa RAM (~3-5 MB)
                self._vectors = vecs.astype(np.float16, copy=False)
                # Lấy danh sách id đúng thứ tự vector (row 0 -> id thứ 0)
                cur = self._conn.execute("SELECT id FROM chunks ORDER BY id ASC")
                self._chunk_ids = [int(r["id"]) for r in cur.fetchall()]
                if len(self._chunk_ids) != self._vectors.shape[0]:
                    raise ValueError(
                        f"Số chunk trong SQLite ({len(self._chunk_ids)}) không khớp ma trận vector ({self._vectors.shape[0]})."
                    )

            self.loaded = True

    def _ensure_embed_model(self) -> Any:
        if self._embed_available is False:
            return None
        if self._embed_model is not None:
            return self._embed_model
        with self._lock:
            if self._embed_model is not None:
                return self._embed_model
            try:
                from fastembed import TextEmbedding

                model_name = self.manifest.get("embed_model_name") or self.embed_model_name
                self._embed_model = TextEmbedding(model_name=model_name)
                self._embed_available = True
            except Exception as exc:
                print(f"[WARN] Không thể tải FastEmbed ONNX ({exc}). Tự động dùng chỉ FTS5 BM25.")
                self._embed_available = False
                return None
            return self._embed_model

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            self._vectors = None
            self._embed_model = None
            self.loaded = False

    def _fts_search(self, query: str, limit: int = 30) -> list[tuple[int, float]]:
        fts_q = build_fts_query(query)
        if not fts_q or self._conn is None:
            return []
        try:
            cur = self._conn.execute(
                """
                SELECT rowid AS id, bm25(chunks_fts, 2.5, 2.0, 1.5, 1.0, 0.9) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_q, limit),
            )
            return [(int(r["id"]), float(r["rank"])) for r in cur.fetchall()]
        except sqlite3.OperationalError:
            return []

    def _dense_search(self, query: str, limit: int = 30) -> list[tuple[int, float]]:
        if not settings.enable_dense or self._vectors is None or not self._chunk_ids:
            return []
        model = self._ensure_embed_model()
        if model is None:
            return []
        try:
            q_emb = list(model.embed([query]))[0].astype(np.float32)
            norm = np.linalg.norm(q_emb)
            if norm == 0:
                return []
            q_emb /= norm
            # Dot product nhanh (convert từng block hoặc cả ma trận nhỏ ~4000x384 -> ~6MB tạm)
            scores = self._vectors.astype(np.float32) @ q_emb
            k = min(limit, scores.shape[0])
            top_idx = np.argpartition(scores, -k)[-k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
            return [(self._chunk_ids[int(i)], float(scores[int(i)])) for i in top_idx]
        except Exception as exc:
            print(f"[WARN] Dense search lỗi ({exc}), fallback sang FTS5.")
            return []

    def _fetch_chunks(self, ids: list[int]) -> dict[int, dict[str, Any]]:
        if not ids or self._conn is None:
            return {}
        placeholders = ",".join("?" for _ in ids)
        cur = self._conn.execute(
            f"""
            SELECT id, doc_id, source, law_title, category, year, priority,
                   article, clause, point, text
            FROM chunks
            WHERE id IN ({placeholders})
            """,
            ids,
        )
        return {int(r["id"]): dict(r) for r in cur.fetchall()}

    def _search_single(
        self,
        query: str,
        top_k: int = 5,
        use_dense: bool = True,
        category_filter: Optional[str] = None,
        priority_boost: float = 0.0025,
    ) -> list[dict[str, Any]]:
        if not self.loaded:
            self.load()

        pool = max(top_k * 8, 35)
        fts_hits = self._fts_search(query, limit=pool)
        dense_hits = self._dense_search(query, limit=pool) if use_dense else []

        # Reciprocal Rank Fusion (k=60 chuẩn)
        k_rrf = 60.0
        rrf_scores: dict[int, float] = {}
        dense_map: dict[int, float] = {}

        for rank, (cid, _) in enumerate(fts_hits):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + rank + 1)
        for rank, (cid, dscore) in enumerate(dense_hits):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.15 / (k_rrf + rank + 1)
            dense_map[cid] = dscore

        if not rrf_scores:
            return []

        top_candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[: max(top_k * 6, 30)]
        cand_ids = [cid for cid, _ in top_candidates]
        rows = self._fetch_chunks(cand_ids)

        q_article = extract_article_number(query)
        q_article_norm = strip_accents(q_article).lower() if q_article else None
        q_norm = strip_accents(query).lower()
        q_words = set(w for w in q_norm.split() if len(w) >= 2)

        # Các cụm từ pháp lý đặc trưng cần ưu tiên khớp chính xác (bigram/trigram/phrase)
        LEGAL_PHRASES = [
            "giam tru gia canh", "bieu thue luy tien", "ho so khai thue",
            "tung lan phat sinh", "thoi han nop", "tien cham nop",
            "nguoi nop thue", "pham vi dieu chinh", "doi tuong chiu thue",
            "khong chiu thue", "ho kinh doanh", "thue khoan",
            "hoa don dien tu", "may tinh tien", "thue suat thue tndn",
            "thu nhap doanh nghiep", "thu nhap ca nhan", "gia tri gia tang",
            "cuong che", "khieu nai", "bao mat thong tin", "vi pham hanh chinh",
            "gia han nop thue", "khai bo sung", "quyet toan thue",
        ]
        active_phrases = [ph for ph in LEGAL_PHRASES if ph in q_norm]

        ranked: list[dict[str, Any]] = []
        seen_signatures: set[str] = set()

        for cid, base_rrf in top_candidates:
            row = rows.get(cid)
            if not row:
                continue
            if category_filter and row.get("category") != category_filter:
                continue

            score = base_rrf
            # Ưu tiên nhẹ cho văn bản mới/còn hiệu lực (priority: 1=cũ, 2=còn hiệu lực, 3=cập nhật 2025-2026)
            prio = int(row.get("priority") or 1)
            if priority_boost > 0:
                score += (prio - 1) * priority_boost

            # Cộng điểm nếu khớp đúng số hiệu Điều
            art = normalize_nfc(row.get("article") or "")
            if q_article_norm and art and strip_accents(art).lower() == q_article_norm:
                score += 0.012

            # Cộng điểm khi khớp cụm từ pháp lý chính xác trong text hoặc tiêu đề
            text_norm_full = strip_accents(row["text"][:900]).lower()
            art_norm = strip_accents(art).lower()
            title_norm = strip_accents(row.get("law_title") or "").lower()
            for ph in active_phrases:
                if ph in art_norm:
                    score += 0.010
                elif ph in text_norm_full:
                    score += 0.005

            # Cộng điểm khi chứa số hiệu văn bản / năm được hỏi cụ thể
            for num_hint in ["2026", "2025", "110/2025", "198/2025", "67/2025", "48/2024", "70/2025", "109/2025", "38/2019", "125/2020"]:
                if num_hint in q_norm and (num_hint in title_norm or num_hint in text_norm_full):
                    score += 0.009

            # Cộng điểm nhỏ cho mật độ từ khóa query xuất hiện trong chunk
            text_words = set(text_norm_full.split())
            overlap = len(q_words & text_words) / max(1, len(q_words))
            score += overlap * 0.006

            # Khử trùng lặp gần đúng dựa trên 140 ký tự đầu chuẩn hóa
            sig = strip_accents(row["text"][:140]).lower().strip()
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

            ranked.append(
                {
                    "chunk_id": cid,
                    "doc_id": row["doc_id"],
                    "source": row["source"],
                    "law_title": row["law_title"],
                    "category": row["category"],
                    "year": row["year"],
                    "priority": prio,
                    "article": art,
                    "clause": normalize_nfc(row.get("clause") or ""),
                    "point": normalize_nfc(row.get("point") or ""),
                    "text": normalize_nfc(row["text"]),
                    "score": round(score, 5),
                    "dense_score": round(dense_map.get(cid, 0.0), 4),
                    "overlap": round(overlap, 3),
                }
            )

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_dense: bool = True,
        category_filter: Optional[str] = None,
        priority_boost: float = 0.0025,
    ) -> list[dict[str, Any]]:
        """Tìm kiếm lai có hỗ trợ câu hỏi ghép đa ý."""
        sub_queries = split_multi_intent_query(query)
        if len(sub_queries) == 1:
            return self._search_single(
                query,
                top_k=top_k,
                use_dense=use_dense,
                category_filter=category_filter,
                priority_boost=priority_boost,
            )

        # Câu hỏi đa ý: lấy top kết quả cho từng vế rồi xen kẽ (round-robin) và khử trùng lặp
        per_sub = max(2, (top_k + len(sub_queries) - 1) // len(sub_queries) + 1)
        sub_results = [
            self._search_single(
                sq,
                top_k=per_sub,
                use_dense=use_dense,
                category_filter=category_filter,
                priority_boost=priority_boost,
            )
            for sq in sub_queries
        ]
        # Thêm kết quả từ câu gốc để đảm bảo không sót ngữ cảnh chung
        full_res = self._search_single(
            query,
            top_k=top_k,
            use_dense=use_dense,
            category_filter=category_filter,
            priority_boost=priority_boost,
        )

        merged: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for rank_idx in range(per_sub):
            for sr in sub_results:
                if rank_idx < len(sr) and sr[rank_idx]["chunk_id"] not in seen_ids:
                    seen_ids.add(sr[rank_idx]["chunk_id"])
                    merged.append(sr[rank_idx])
        for item in full_res:
            if item["chunk_id"] not in seen_ids:
                seen_ids.add(item["chunk_id"])
                merged.append(item)
        return merged[: max(top_k, len(sub_queries) * 2)]

    def list_documents(
        self,
        search: str = "",
        category: str = "",
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        if not self.loaded:
            self.load()
        assert self._conn is not None

        clauses: list[str] = []
        params: list[Any] = []
        if category and category.upper() != "ALL":
            clauses.append("category = ?")
            params.append(category.upper())
        if search.strip():
            s_norm = f"%{strip_accents(search.strip()).lower()}%"
            clauses.append("(lower(search_text) LIKE ? OR lower(law_title) LIKE ? OR lower(source) LIKE ?)")
            params.extend([s_norm, f"%{search.strip().lower()}%", f"%{search.strip().lower()}%"])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        total = int(
            self._conn.execute(f"SELECT COUNT(*) FROM documents {where_sql}", params).fetchone()[0]
        )

        offset = max(0, (page - 1) * page_size)
        cur = self._conn.execute(
            f"""
            SELECT doc_id, source, law_title, category, year, priority, status_note, chunk_count
            FROM documents
            {where_sql}
            ORDER BY priority DESC, year DESC, law_title ASC
            LIMIT ? OFFSET ?
            """,
            [*params, page_size, offset],
        )
        items = [dict(r) for r in cur.fetchall()]
        cats = [
            {"category": r["category"], "count": int(r["cnt"])}
            for r in self._conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM documents GROUP BY category ORDER BY cnt DESC"
            ).fetchall()
        ]
        return {"total": total, "page": page, "page_size": page_size, "categories": cats, "items": items}

    def get_document_chunks(self, doc_id: str, limit: int = 40) -> dict[str, Any]:
        if not self.loaded:
            self.load()
        assert self._conn is not None

        doc_row = self._conn.execute(
            "SELECT doc_id, source, law_title, category, year, priority, status_note, chunk_count FROM documents WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        if not doc_row:
            return {}

        chunks_cur = self._conn.execute(
            """
            SELECT id, article, clause, point, text
            FROM chunks
            WHERE doc_id = ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (doc_id, limit),
        )
        return {
            "document": dict(doc_row),
            "chunks": [dict(r) for r in chunks_cur.fetchall()],
        }

    def _save_vectors_and_manifest_unlocked(self, doc_count: int, chunk_count: int) -> None:
        """Ghi nguyên tử ma trận vectors_fp16.npy và index_manifest.json (phải giữ self._lock)."""
        if self._vectors is not None:
            tmp_path = self.vectors_path.with_name(self.vectors_path.stem + ".tmp.npy")
            with tmp_path.open("wb") as f:
                np.save(f, self._vectors)
            os.replace(tmp_path, self.vectors_path)
            dim = int(self._vectors.shape[1])
        else:
            dim = int(self.manifest.get("embedding_dim", 384))

        self.manifest.update(
            {
                "embed_model_name": self.manifest.get("embed_model_name") or self.embed_model_name,
                "embedding_dim": dim,
                "chunk_count": chunk_count,
                "doc_count": doc_count,
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        tmp_m = self.manifest_path.with_name(self.manifest_path.stem + ".tmp.json")
        tmp_m.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_m, self.manifest_path)

    def ingest_document(
        self,
        law_title: str,
        source_filename: str,
        category: str,
        year: str,
        priority: int,
        status_note: str,
        chunks_data: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Nạp trực tiếp tài liệu mới vào SQLite FTS5 + vectors_fp16.npy (có hiệu lực ngay)."""
        if not self.loaded:
            self.load()
        if not chunks_data:
            raise ValueError("Tài liệu không có đoạn văn bản hợp lệ để nạp.")

        # Chỉ mã hóa vector ONNX khi bật chế độ dense (ENABLE_DENSE=true) và đang nạp ma trận vector
        use_vec = settings.enable_dense and self._vectors is not None
        new_vecs: Optional[np.ndarray] = None
        if use_vec:
            embed_model = self._ensure_embed_model()
            if embed_model is None:
                raise RuntimeError(
                    "Không nạp được model FastEmbed ONNX để mã hóa tài liệu mới, "
                    "hủy ghi để tránh lệch kích thước giữa SQLite và vectors_fp16.npy."
                )
            texts = [
                f"{law_title} {c.get('article','')}: {c['text'][:1000]}"
                for c in chunks_data
            ]
            vecs = np.vstack([v for v in embed_model.embed(texts)]).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs /= norms
            new_vecs = vecs.astype(np.float16)

        short_ts = f"{int(time.time()) % 1000000:06d}"
        doc_id = f"upload-{_slugify(law_title or source_filename)}-{short_ts}"
        cat = (category or "OTHER").upper().strip()
        clean_title = normalize_nfc(law_title.strip()) or normalize_nfc(source_filename)
        clean_src = normalize_nfc(source_filename)

        with self._lock:
            assert self._conn is not None

            search_text = strip_accents(f"{clean_title} {clean_src} {status_note}").lower()
            cur = self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM chunks")
            next_id = int(cur.fetchone()[0]) + 1

            inserted_ids: list[int] = []
            try:
                self._conn.execute(
                    """
                    INSERT INTO documents (doc_id, source, law_title, category, year, priority, status_note, chunk_count, search_text)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (doc_id, clean_src, clean_title, cat, year, int(priority), status_note, len(chunks_data), search_text),
                )
                for offset, c in enumerate(chunks_data):
                    cid = next_id + offset
                    art = normalize_nfc(c.get("article") or "")
                    clause = normalize_nfc(c.get("clause") or "")
                    point = normalize_nfc(c.get("point") or "")
                    txt = normalize_nfc(c["text"])
                    no_dia = strip_accents(f"{clean_title} {art} {txt}").lower()
                    self._conn.execute(
                        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (cid, doc_id, clean_src, clean_title, cat, year, int(priority), art, clause, point, txt, no_dia),
                    )
                    self._conn.execute(
                        "INSERT INTO chunks_fts(rowid, law_title, article, text_nodiacritics, text, source) VALUES (?, ?, ?, ?, ?, ?)",
                        (cid, strip_accents(clean_title).lower(), strip_accents(art).lower(), no_dia, txt, clean_src),
                    )
                    inserted_ids.append(cid)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

            if self._vectors is not None and new_vecs is not None:
                self._vectors = np.vstack([self._vectors, new_vecs])
                self._chunk_ids.extend(inserted_ids)

            total_docs = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            total_chunks = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            self._save_vectors_and_manifest_unlocked(total_docs, total_chunks)

        return {
            "doc_id": doc_id,
            "law_title": clean_title,
            "source": clean_src,
            "category": cat,
            "year": year,
            "chunks_added": len(inserted_ids),
            "total_docs": total_docs,
            "total_chunks": total_chunks,
        }

    def delete_uploaded_document(self, doc_id: str) -> dict[str, Any]:
        """Xóa tài liệu do người dùng tải lên (chỉ cho phép doc_id bắt đầu bằng 'upload-')."""
        if not self.loaded:
            self.load()
        if not doc_id.startswith("upload-"):
            raise PermissionError("Chỉ được phép xóa tài liệu do người dùng tải lên (upload-*).")

        with self._lock:
            assert self._conn is not None
            row = self._conn.execute(
                "SELECT doc_id, source FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if not row:
                raise LookupError(f"Không tìm thấy tài liệu: {doc_id}")
            source_name = str(row["source"])

            id_rows = self._conn.execute(
                "SELECT id FROM chunks WHERE doc_id = ? ORDER BY id ASC", (doc_id,)
            ).fetchall()
            del_ids = {int(r["id"]) for r in id_rows}

            try:
                for cid in del_ids:
                    self._conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

            if self._vectors is not None and del_ids:
                keep_mask = np.array([cid not in del_ids for cid in self._chunk_ids], dtype=bool)
                self._vectors = np.ascontiguousarray(self._vectors[keep_mask])
                self._chunk_ids = [cid for cid in self._chunk_ids if cid not in del_ids]

            total_docs = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            total_chunks = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            self._save_vectors_and_manifest_unlocked(total_docs, total_chunks)

        return {
            "deleted_doc_id": doc_id,
            "source": source_name,
            "chunks_removed": len(del_ids),
            "total_docs": total_docs,
            "total_chunks": total_chunks,
        }

    def get_stats(self) -> dict[str, Any]:
        if not self.loaded:
            self.load()
        assert self._conn is not None
        doc_count = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        vec_mb = (
            round(self._vectors.nbytes / (1024 * 1024), 2) if self._vectors is not None else 0.0
        )
        sqlite_mb = (
            round(self.sqlite_path.stat().st_size / (1024 * 1024), 2)
            if self.sqlite_path.exists()
            else 0.0
        )
        return {
            "doc_count": doc_count,
            "chunk_count": chunk_count,
            "vectors_ram_mb": vec_mb,
            "sqlite_disk_mb": sqlite_mb,
            "embed_model": self.manifest.get("embed_model_name", self.embed_model_name),
            "embedding_dim": self.manifest.get("embedding_dim", 0),
            "built_at": self.manifest.get("built_at", ""),
        }
