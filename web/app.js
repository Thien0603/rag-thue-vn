/* Giao diện Web cho RAG Thuế Việt Nam v2 - Vanilla JS nhẹ, không node_modules, không alert/confirm/prompt */
(() => {
  const QUICK_PROMPTS = [
    "Mức giảm trừ gia cảnh và biểu thuế TNCN mới nhất năm 2026 là gì?",
    "Tính thuế thu nhập cá nhân cho ông A có thu nhập từ tiền lương là 30 triệu đồng/tháng. Biết giảm trừ gia cảnh cho bản thân là 11 triệu đồng.",
    "Tính thuế GTGT phải nộp cho doanh nghiệp có doanh thu bán hàng 500 triệu đồng, thuế suất 10%, thuế đầu vào được khấu trừ 30 triệu đồng.",
    "Hồ sơ khai thuế đối với loại thuế khai và nộp theo từng lần phát sinh nghĩa vụ thuế bao gồm những gì?",
    "Hộ kinh doanh có phải nộp thuế GTGT không và thời hạn nộp tờ khai thuế tháng là khi nào?",
    "Thuế suất thuế TNDN đối với doanh nghiệp thông thường là bao nhiêu? Tính số thuế TNDN một công ty phải nộp nếu có lợi nhuận chịu thuế trong năm là 850 triệu đồng.",
    "Tỷ lệ tính tiền chậm nộp thuế mỗi ngày được quy định là bao nhiêu? Tôi nợ 120 triệu tiền thuế và đã quá hạn 45 ngày, hãy tính tổng số tiền phạt tôi phải nộp.",
  ];

  const CATEGORY_LABELS = {
    ALL: "Tất cả",
    UPDATE_2026: "Cập nhật 2025–2026",
    QLT: "Quản lý thuế",
    GTGT: "Thuế GTGT",
    TNDN: "Thuế TNDN",
    TNCN: "Thuế TNCN",
    HDDT: "Hóa đơn ĐT",
    XPHC: "Xử phạt",
    HKD: "Hộ kinh doanh",
    OTHER: "Khác",
  };

  const ROUTE_LABELS = {
    INFO: { text: "Tra cứu RAG", cls: "" },
    CALC: { text: "Tính toán", cls: "calc" },
    HYBRID: { text: "Kết hợp RAG + Tính", cls: "hybrid" },
    GREETING: { text: "Chào hỏi", cls: "other" },
    OTHER: { text: "Ngoài phạm vi", cls: "other" },
  };

  const TAB_META = {
    chat: {
      title: "Hỏi đáp Pháp luật Thuế Việt Nam",
      sub: "Tìm kiếm lai (FTS5 BM25 + Vector ONNX) kèm căn cứ pháp lý & tính toán chính xác",
    },
    calc: {
      title: "Máy tính Thuế tương tác",
      sub: "Hỗ trợ GTGT, TNDN (15%/17%/20%), TNCN (2026 & trước 2026), Tiền chậm nộp 0,03%/ngày",
    },
    docs: {
      title: "Kho Văn bản Pháp luật",
      sub: "Danh mục văn bản thật nạp trực tiếp từ cơ sở dữ liệu RAG SQLite",
    },
  };

  const STORAGE_CHAT = "rag_thue_v2_chat_history";
  const STORAGE_LLM = "rag_thue_v2_llm_config";

  let messages = loadJson(STORAGE_CHAT, []);
  let llmConfig = loadJson(STORAGE_LLM, { backend: "extractive", api_base: "http://localhost:11434/v1", model: "qwen2.5:3b", api_key: "" });
  let currentCategory = "ALL";
  let docsLoaded = false;

  // Helpers
  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }
  function saveJson(key, val) {
    try { localStorage.setItem(key, JSON.stringify(val)); } catch {}
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtVnd(num) {
    return Math.round(Number(num || 0)).toLocaleString("vi-VN") + " đ";
  }

  function showToast(msg) {
    const wrap = document.getElementById("toastContainer");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    wrap.appendChild(el);
    setTimeout(() => el.remove(), 2600);
  }

  // Render Markdown an toàn (chống XSS)
  function renderMarkdown(raw) {
    const text = escapeHtml(raw || "");
    const lines = text.split("\n");
    const out = [];
    let inList = false;

    const inlineFmt = (s) =>
      s
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
        .replace(/_([^_\n]+)_/g, "<em>$1</em>");

    for (const line of lines) {
      const t = line.trim();
      if (!t) {
        if (inList) { out.push("</ul>"); inList = false; }
        continue;
      }
      if (t === "---") {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<hr />");
        continue;
      }
      if (t.startsWith("### ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<h3>${inlineFmt(t.slice(4))}</h3>`);
        continue;
      }
      if (t.startsWith("&gt; ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<blockquote>${inlineFmt(t.slice(5))}</blockquote>`);
        continue;
      }
      if (t.startsWith("- ")) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${inlineFmt(t.slice(2))}</li>`);
        continue;
      }
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p>${inlineFmt(t)}</p>`);
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  // Navigation
  function switchTab(tabId) {
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
    const meta = TAB_META[tabId];
    if (meta) {
      document.getElementById("pageTitle").textContent = meta.title;
      document.getElementById("pageSubtitle").textContent = meta.sub;
    }
    document.getElementById("chatActions").style.visibility = tabId === "chat" ? "visible" : "hidden";
    document.getElementById("sidebar").classList.remove("open");

    if (tabId === "docs" && !docsLoaded) {
      loadDocuments();
    }
  }

  // Health polling
  async function refreshHealth() {
    const dot = document.getElementById("statusDot");
    const txt = document.getElementById("statusText");
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(res.status);
      const data = await res.json();
      dot.className = "status-dot online";
      txt.textContent = data.index_loaded ? "Hệ thống sẵn sàng" : "Chưa có index";
      document.getElementById("metricDocs").textContent = `${data.doc_count} văn bản · ${data.chunk_count} đoạn`;
      document.getElementById("metricRam").textContent = `${data.ram_mb} MB RAM`;
      const activeMode = llmConfig.backend === "openai_compat" ? `API (${llmConfig.model})` : llmConfig.backend;
      document.getElementById("metricBackend").textContent = `Chế độ: ${activeMode}`;
    } catch {
      dot.className = "status-dot offline";
      txt.textContent = "Mất kết nối API";
    }
  }

  // Chat UI
  function ensureWelcomeMessage() {
    if (messages.length === 0) {
      messages.push({
        role: "bot",
        answer:
          "Xin chào! Tôi là **Trợ lý Pháp luật Thuế Việt Nam**.\n\n" +
          "Bạn có thể hỏi về **Luật GTGT, TNDN, TNCN, Quản lý thuế, Hóa đơn điện tử (cập nhật 2025–2026)** " +
          "hoặc yêu cầu **tính toán trực tiếp** số tiền thuế phải nộp. Chọn nhanh một gợi ý ở cột trái hoặc nhập câu hỏi bên dưới.",
        route: "GREETING",
        backend: "system",
        latency_ms: 0,
        sources: [],
      });
    }
  }

  function renderMessages() {
    ensureWelcomeMessage();
    const stream = document.getElementById("chatStream");
    stream.innerHTML = "";

    messages.forEach((m) => {
      const row = document.createElement("div");
      row.className = `msg-row ${m.role === "user" ? "user" : "bot"}`;

      if (m.role === "user") {
        row.innerHTML = `<div class="bubble">${escapeHtml(m.text)}</div>`;
      } else {
        const routeInfo = ROUTE_LABELS[m.route] || ROUTE_LABELS.INFO;
        const srcHtml =
          m.sources && m.sources.length
            ? `
            <details class="sources-box">
              <summary>Xem ${m.sources.length} nguồn trích dẫn pháp lý</summary>
              <div class="source-list">
                ${m.sources
                  .map(
                    (s) => `
                  <div class="source-item">
                    <div class="source-head">
                      <span>${escapeHtml(s.law_title || s.source)}${s.article ? " — " + escapeHtml(s.article) : ""}${s.clause ? " " + escapeHtml(s.clause) : ""}</span>
                      <span>${escapeHtml(s.year || "")}</span>
                    </div>
                    <div class="source-text">${escapeHtml(s.text)}</div>
                  </div>`
                  )
                  .join("")}
              </div>
            </details>`
            : "";

        const metaHtml =
          m.backend !== "system"
            ? `
            <div class="msg-meta">
              <span class="badge ${routeInfo.cls}">${routeInfo.text}</span>
              ${m.tax_type ? `<span class="badge">${escapeHtml(m.tax_type)}</span>` : ""}
              <span>${escapeHtml(m.backend || "")}</span>
              ${m.latency_ms ? `<span>· ${m.latency_ms} ms</span>` : ""}
              <button class="copy-btn" type="button">Sao chép</button>
            </div>`
            : "";

        row.innerHTML = `
          <div class="avatar" aria-hidden="true">AI</div>
          <div class="bubble">
            <div class="md-body">${renderMarkdown(m.answer)}</div>
            ${srcHtml}
            ${metaHtml}
          </div>`;

        const copyBtn = row.querySelector(".copy-btn");
        if (copyBtn) {
          copyBtn.addEventListener("click", () => {
            navigator.clipboard?.writeText(m.answer || "").then(() => showToast("Đã sao chép câu trả lời."));
          });
        }
      }
      stream.appendChild(row);
    });

    stream.scrollTop = stream.scrollHeight;
  }

  async function sendChat(text) {
    const query = (text || "").trim();
    if (!query) return;
    switchTab("chat");

    const input = document.getElementById("chatInput");
    const sendBtn = document.getElementById("sendBtn");
    input.value = "";
    input.style.height = "auto";

    messages.push({ role: "user", text: query });
    renderMessages();

    // Typing indicator
    const stream = document.getElementById("chatStream");
    const typing = document.createElement("div");
    typing.className = "msg-row bot";
    typing.innerHTML = `<div class="avatar">AI</div><div class="bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
    stream.appendChild(typing);
    stream.scrollTop = stream.scrollHeight;

    sendBtn.disabled = true;
    try {
      const payload = { query, top_k: 4, use_dense: true };
      if (llmConfig.backend && llmConfig.backend !== "extractive") {
        payload.llm_override = {
          backend: llmConfig.backend,
          api_base: llmConfig.api_base || undefined,
          model: llmConfig.model || undefined,
          api_key: llmConfig.api_key || undefined,
        };
      }
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      messages.push({
        role: "bot",
        answer: data.answer,
        route: data.route,
        tax_type: data.tax_type,
        backend: data.backend,
        latency_ms: data.latency_ms,
        sources: data.sources || [],
      });
      saveJson(STORAGE_CHAT, messages.slice(-40));
    } catch (err) {
      messages.push({
        role: "bot",
        answer: `**Không thể kết nối máy chủ.**\nVui lòng kiểm tra server Python đã chạy chưa. Chi tiết: \`${err}\``,
        route: "OTHER",
        backend: "error",
        sources: [],
      });
    } finally {
      sendBtn.disabled = false;
      renderMessages();
      refreshHealth();
    }
  }

  // Interactive Calculator
  function renderCalcResult(data) {
    const container = document.getElementById("calcResult");
    if (!data.ok) {
      container.innerHTML = `<div class="note-box"><strong>Lỗi:</strong> ${escapeHtml(data.error || "Dữ liệu chưa hợp lệ.")}</div>`;
      return;
    }

    const breakdownHtml =
      data.breakdown && data.breakdown.length
        ? `
        <h4 style="margin:14px 0 4px;">Bảng tính lũy tiến từng bậc</h4>
        <table class="data-table">
          <thead>
            <tr>
              <th>Bậc</th>
              <th class="num">Phần thu nhập</th>
              <th class="num">Thuế suất</th>
              <th class="num">Tiền thuế</th>
            </tr>
          </thead>
          <tbody>
            ${data.breakdown
              .map(
                (b) => `
              <tr>
                <td>Bậc ${b.level}</td>
                <td class="num">${fmtVnd(b.income)}</td>
                <td class="num">${escapeHtml(b.rate_label)}</td>
                <td class="num"><strong>${fmtVnd(b.tax)}</strong></td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>`
        : "";

    const warningsHtml = (data.warnings || [])
      .map((w) => `<div class="note-box"><strong>Lưu ý:</strong> ${escapeHtml(w)}</div>`)
      .join("");

    container.innerHTML = `
      <div class="result-hero">
        <div class="label">${escapeHtml(data.tax_type)} · Kết quả ước tính</div>
        <div class="amount">${fmtVnd(data.primary_amount)}</div>
        <div style="font-size:13px; color:#2b4159; margin-top:4px;">${escapeHtml(data.summary)}</div>
      </div>
      <h4 style="margin:10px 0 4px;">Công thức áp dụng</h4>
      <ul style="margin:4px 0 10px; padding-left:18px; font-size:13px;">
        ${(data.formulas || []).map((f) => `<li>${escapeHtml(f)}</li>`).join("")}
      </ul>
      <h4 style="margin:10px 0 4px;">Chi tiết từng bước</h4>
      <ul style="margin:4px 0 10px; padding-left:18px; font-size:13px;">
        ${(data.steps || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("")}
      </ul>
      ${breakdownHtml}
      ${warningsHtml}
      <p style="margin:12px 0 0; font-size:12.5px; color:#5a6b80;">
        <strong>Căn cứ pháp lý:</strong> ${escapeHtml(data.legal_ref || "")}
      </p>
    `;
  }

  async function runCalc(payload) {
    try {
      const res = await fetch("/api/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      renderCalcResult(data);
    } catch (err) {
      showToast(`Lỗi tính toán: ${err}`);
    }
  }

  // Documents Browser
  async function loadDocuments() {
    const q = document.getElementById("docSearchInput").value.trim();
    const listPane = document.getElementById("docsList");
    listPane.innerHTML = `<div class="empty-state"><p>Đang tải danh sách văn bản...</p></div>`;
    try {
      const params = new URLSearchParams({ q, category: currentCategory, page: "1", page_size: "100" });
      const res = await fetch(`/api/documents?${params}`);
      const data = await res.json();
      docsLoaded = true;

      // Render category chips
      const chipWrap = document.getElementById("docCategoryChips");
      const allChips = [{ category: "ALL", count: data.categories.reduce((a, b) => a + b.count, 0) }, ...data.categories];
      chipWrap.innerHTML = allChips
        .map(
          (c) =>
            `<button type="button" class="chip ${c.category === currentCategory ? "active" : ""}" data-cat="${escapeHtml(c.category)}">${escapeHtml(CATEGORY_LABELS[c.category] || c.category)} (${c.count})</button>`
        )
        .join("");
      chipWrap.querySelectorAll(".chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          currentCategory = btn.dataset.cat;
          loadDocuments();
        });
      });

      if (!data.items.length) {
        listPane.innerHTML = `<div class="empty-state"><p>Không tìm thấy văn bản khớp từ khóa.</p></div>`;
        return;
      }

      listPane.innerHTML = "";
      data.items.forEach((doc) => {
        const el = document.createElement("button");
        el.type = "button";
        el.className = "doc-item";
        el.innerHTML = `
          <h4>${escapeHtml(doc.law_title)}</h4>
          <div class="doc-item-meta">
            <span class="badge">${escapeHtml(CATEGORY_LABELS[doc.category] || doc.category)}</span>
            ${doc.year ? `<span>Năm ${escapeHtml(doc.year)}</span>` : ""}
            <span>${doc.chunk_count} đoạn</span>
          </div>`;
        el.addEventListener("click", () => {
          listPane.querySelectorAll(".doc-item").forEach((x) => x.classList.remove("active"));
          el.classList.add("active");
          loadDocumentDetail(doc.doc_id);
        });
        listPane.appendChild(el);
      });
    } catch (err) {
      listPane.innerHTML = `<div class="note-box">Lỗi tải danh sách văn bản: ${escapeHtml(err)}</div>`;
    }
  }

  async function loadDocumentDetail(docId) {
    const pane = document.getElementById("docDetailPane");
    pane.innerHTML = `<div class="empty-state"><p>Đang nạp nội dung...</p></div>`;
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(docId)}?limit=40`);
      const data = await res.json();
      const doc = data.document;
      const isUploaded = String(doc.doc_id || "").startsWith("upload-");
      pane.innerHTML = `
        <div class="doc-detail-head">
          <div>
            <h3 style="margin:0 0 6px;">${escapeHtml(doc.law_title)}</h3>
            <div class="doc-item-meta" style="margin-bottom:10px;">
              <span class="badge">${escapeHtml(CATEGORY_LABELS[doc.category] || doc.category)}</span>
              <span>Nguồn gốc: ${escapeHtml(doc.source)}</span>
              <span>${doc.chunk_count} đoạn (hiển thị ${data.chunks.length} đoạn đầu)</span>
            </div>
          </div>
          ${isUploaded ? `<button type="button" class="btn-danger" id="deleteDocBtn">Xóa tài liệu</button>` : ""}
        </div>
        ${doc.status_note ? `<div class="note-box" style="margin-bottom:12px;">${escapeHtml(doc.status_note)}</div>` : ""}
        ${data.chunks
          .map(
            (c) => `
          <div class="chunk-card">
            <h5>${escapeHtml(c.article || "Nội dung")}${c.clause ? " · " + escapeHtml(c.clause) : ""}${c.point ? " · " + escapeHtml(c.point) : ""}</h5>
            <p>${escapeHtml(c.text)}</p>
          </div>`
          )
          .join("")}
      `;

      const delBtn = pane.querySelector("#deleteDocBtn");
      if (delBtn) {
        let armed = false;
        let resetTimer = null;
        delBtn.addEventListener("click", async () => {
          if (!armed) {
            armed = true;
            delBtn.classList.add("confirming");
            delBtn.textContent = "Nhấn lại để xác nhận xóa";
            resetTimer = setTimeout(() => {
              armed = false;
              delBtn.classList.remove("confirming");
              delBtn.textContent = "Xóa tài liệu";
            }, 4000);
            return;
          }
          clearTimeout(resetTimer);
          delBtn.disabled = true;
          delBtn.textContent = "Đang xóa...";
          try {
            const dRes = await fetch(`/api/documents/${encodeURIComponent(doc.doc_id)}`, { method: "DELETE" });
            if (!dRes.ok) {
              const errData = await dRes.json().catch(() => ({}));
              throw new Error(errData.detail || `HTTP ${dRes.status}`);
            }
            showToast(`Đã xóa tài liệu "${doc.law_title}".`);
            pane.innerHTML = `<div class="empty-state"><h3>Chi tiết văn bản</h3><p>Chọn một văn bản bên trái để xem các điều khoản đã được nạp vào kho tri thức RAG.</p></div>`;
            loadDocuments();
            refreshHealth();
          } catch (err) {
            showToast(`Không xóa được: ${err.message}`);
            delBtn.disabled = false;
            delBtn.classList.remove("confirming");
            delBtn.textContent = "Xóa tài liệu";
            armed = false;
          }
        });
      }
    } catch (err) {
      pane.innerHTML = `<div class="note-box">Không tải được chi tiết văn bản: ${escapeHtml(err)}</div>`;
    }
  }

  // Upload Modal
  function openUploadModal() {
    document.getElementById("uploadForm").reset();
    document.getElementById("uploadYear").value = "2026";
    document.getElementById("uploadErrorBox").classList.add("hidden");
    document.getElementById("uploadErrorBox").textContent = "";
    document.getElementById("uploadModal").classList.remove("hidden");
  }
  function closeUploadModal() {
    document.getElementById("uploadModal").classList.add("hidden");
  }

  async function handleUploadSubmit(e) {
    e.preventDefault();
    const fileInput = document.getElementById("uploadFile");
    const errBox = document.getElementById("uploadErrorBox");
    const submitBtn = document.getElementById("submitUploadBtn");
    errBox.classList.add("hidden");

    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      errBox.textContent = "Vui lòng chọn một file .pdf, .docx, .txt hoặc .md.";
      errBox.classList.remove("hidden");
      return;
    }

    const fd = new FormData();
    fd.append("file", file);
    fd.append("law_title", document.getElementById("uploadLawTitle").value.trim());
    fd.append("category", document.getElementById("uploadCategory").value);
    fd.append("year", document.getElementById("uploadYear").value.trim() || "2026");
    fd.append("priority", "3");

    submitBtn.disabled = true;
    submitBtn.textContent = "Đang đọc file & tạo vector...";
    try {
      const res = await fetch("/api/documents/upload", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Lỗi HTTP ${res.status}`);
      }
      closeUploadModal();
      showToast(`Đã nạp "${data.law_title}" (${data.chunks_added} đoạn). Có thể hỏi đáp ngay!`);
      currentCategory = "ALL";
      await loadDocuments();
      loadDocumentDetail(data.doc_id);
      refreshHealth();
    } catch (err) {
      errBox.textContent = err.message || String(err);
      errBox.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Nạp vào kho RAG";
    }
  }

  // Settings Modal
  function openSettings() {
    document.getElementById("cfgBackend").value = llmConfig.backend || "extractive";
    document.getElementById("cfgApiBase").value = llmConfig.api_base || "http://localhost:11434/v1";
    document.getElementById("cfgModel").value = llmConfig.model || "qwen2.5:3b";
    document.getElementById("cfgApiKey").value = llmConfig.api_key || "";
    toggleApiFields();
    document.getElementById("settingsModal").classList.remove("hidden");
  }
  function toggleApiFields() {
    const val = document.getElementById("cfgBackend").value;
    document.getElementById("apiFields").classList.toggle("hidden", val !== "openai_compat");
  }

  // Event Wiring
  document.addEventListener("DOMContentLoaded", () => {
    // Nav
    document.querySelectorAll(".nav-item").forEach((b) =>
      b.addEventListener("click", () => switchTab(b.dataset.tab))
    );
    document.getElementById("mobileMenuBtn").addEventListener("click", () =>
      document.getElementById("sidebar").classList.toggle("open")
    );

    // Quick prompts
    const qpWrap = document.getElementById("quickPrompts");
    QUICK_PROMPTS.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-btn";
      btn.textContent = p.length > 76 ? p.slice(0, 74) + "…" : p;
      btn.title = p;
      btn.addEventListener("click", () => sendChat(p));
      qpWrap.appendChild(btn);
    });

    // Chat form
    const chatInput = document.getElementById("chatInput");
    chatInput.addEventListener("input", () => {
      chatInput.style.height = "auto";
      chatInput.style.height = Math.min(chatInput.scrollHeight, 140) + "px";
    });
    chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChat(chatInput.value);
      }
    });
    document.getElementById("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      sendChat(chatInput.value);
    });
    document.getElementById("clearChatBtn").addEventListener("click", () => {
      messages = [];
      saveJson(STORAGE_CHAT, []);
      renderMessages();
      showToast("Đã bắt đầu cuộc hội thoại mới.");
    });

    // Calc tabs & forms
    document.querySelectorAll(".calc-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".calc-tab").forEach((x) => x.classList.remove("active"));
        document.querySelectorAll(".calc-form").forEach((x) => x.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`form-${btn.dataset.calc}`).classList.add("active");
      });
    });

    document.getElementById("form-TNCN").addEventListener("submit", (e) => {
      e.preventDefault();
      const regime = document.querySelector('input[name="tncn_regime"]:checked').value;
      runCalc({
        tax_type: "TNCN",
        gross_income: Number(document.getElementById("tncn_gross").value),
        dependents: Number(document.getElementById("tncn_deps").value || 0),
        regime,
        deduct_mandatory_insurance: document.getElementById("tncn_ins_auto").checked,
      });
    });

    document.getElementById("form-GTGT").addEventListener("submit", (e) => {
      e.preventDefault();
      runCalc({
        tax_type: "GTGT",
        revenue: Number(document.getElementById("gtgt_rev").value),
        vat_rate: Number(document.getElementById("gtgt_rate").value),
        vat_input: Number(document.getElementById("gtgt_input").value || 0),
      });
    });

    document.getElementById("form-TNDN").addEventListener("submit", (e) => {
      e.preventDefault();
      runCalc({
        tax_type: "TNDN",
        taxable_income: Number(document.getElementById("tndn_income").value),
        tax_rate: Number(document.getElementById("tndn_rate").value),
      });
    });

    document.getElementById("form-LATE").addEventListener("submit", (e) => {
      e.preventDefault();
      runCalc({
        tax_type: "LATE",
        tax_amount: Number(document.getElementById("late_amt").value),
        days_late: Number(document.getElementById("late_days").value),
        late_rate: Number(document.getElementById("late_rate").value || 0.0003),
      });
    });

    // Docs search debounce
    let searchTimer;
    document.getElementById("docSearchInput").addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadDocuments, 220);
    });

    // Upload modal
    document.getElementById("openUploadBtn").addEventListener("click", openUploadModal);
    document.getElementById("closeUploadBtn").addEventListener("click", closeUploadModal);
    document.getElementById("cancelUploadBtn").addEventListener("click", closeUploadModal);
    document.getElementById("uploadForm").addEventListener("submit", handleUploadSubmit);

    // Settings modal
    document.getElementById("openSettingsBtn").addEventListener("click", openSettings);
    document.getElementById("closeSettingsBtn").addEventListener("click", () =>
      document.getElementById("settingsModal").classList.add("hidden")
    );
    document.getElementById("cfgBackend").addEventListener("change", toggleApiFields);
    document.getElementById("presetGeminiBtn").addEventListener("click", () => {
      document.getElementById("cfgBackend").value = "openai_compat";
      document.getElementById("cfgApiBase").value = "https://generativelanguage.googleapis.com/v1beta/openai";
      document.getElementById("cfgModel").value = "gemini-2.5-flash";
      toggleApiFields();
      document.getElementById("cfgApiKey").focus();
      showToast("Đã điền sẵn cấu hình Gemini miễn phí. Hãy dán API Key rồi nhấn Lưu.");
    });
    document.getElementById("presetOllamaBtn").addEventListener("click", () => {
      document.getElementById("cfgBackend").value = "openai_compat";
      document.getElementById("cfgApiBase").value = "http://localhost:11434/v1";
      document.getElementById("cfgModel").value = "qwen2.5:3b";
      document.getElementById("cfgApiKey").value = "";
      toggleApiFields();
      showToast("Đã điền sẵn cấu hình Ollama cục bộ.");
    });
    document.getElementById("presetLightBtn").addEventListener("click", () => {
      document.getElementById("cfgBackend").value = "extractive";
      toggleApiFields();
      showToast("Đã chọn chế độ Siêu nhẹ (không dùng LLM).");
    });
    document.getElementById("resetSettingsBtn").addEventListener("click", () => {
      llmConfig = { backend: "extractive", api_base: "http://localhost:11434/v1", model: "qwen2.5:3b", api_key: "" };
      saveJson(STORAGE_LLM, llmConfig);
      document.getElementById("settingsModal").classList.add("hidden");
      refreshHealth();
      showToast("Đã đặt lại về chế độ Trích xuất RAG nhẹ.");
    });
    document.getElementById("saveSettingsBtn").addEventListener("click", () => {
      llmConfig = {
        backend: document.getElementById("cfgBackend").value,
        api_base: document.getElementById("cfgApiBase").value.trim(),
        model: document.getElementById("cfgModel").value.trim(),
        api_key: document.getElementById("cfgApiKey").value.trim(),
      };
      saveJson(STORAGE_LLM, llmConfig);
      document.getElementById("settingsModal").classList.add("hidden");
      refreshHealth();
      showToast("Đã lưu cài đặt kết nối AI.");
    });

    renderMessages();
    refreshHealth();
    setInterval(refreshHealth, 15000);
  });
})();
