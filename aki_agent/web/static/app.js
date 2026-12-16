/* AKI Agent web client: no build step; marked + DOMPurify are vendored. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const state = { sid: null, es: null, busy: false, turn: null, textBlock: null, textBuf: "", thinking: null,
                  tools: new Map(), renderPending: false, sessions: [] };

  // ------------------------------------------------------------------ api
  async function api(path, opts = {}) {
    const init = { credentials: "same-origin", ...opts };
    if (opts.json !== undefined) {
      init.method = opts.method || "POST";
      init.headers = { "Content-Type": "application/json" };
      init.body = JSON.stringify(opts.json);
    }
    const r = await fetch(path, init);
    if (r.status === 401) { showLogin(); throw new Error("请先登录"); }
    const ct = r.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await r.json() : await r.text();
    if (!r.ok) throw new Error((data && data.detail) || r.statusText);
    return data;
  }
  const fileUrl = (p) => `/api/sessions/${state.sid}/files/${p.split("/").map(encodeURIComponent).join("/")}`;
  const fmtSize = (n) => n > 1048576 ? (n / 1048576).toFixed(1) + " MB" : n > 1024 ? (n / 1024).toFixed(0) + " KB" : n + " B";

  // ---------------------------------------------------------------- login
  function showLogin() { $("app-view").classList.add("hidden"); $("login-view").classList.remove("hidden"); $("token").focus(); }
  function showApp() { $("login-view").classList.add("hidden"); $("app-view").classList.remove("hidden"); }
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-error").textContent = "";
    try { await api("/api/login", { json: { token: $("token").value } }); $("token").value = ""; await boot(); }
    catch (err) { $("login-error").textContent = err.message === "invalid token" ? "口令错误" : err.message; }
  });
  $("logout").addEventListener("click", async () => { await api("/api/logout", { json: {} }).catch(() => {}); location.reload(); });

  // --------------------------------------------------------------- status
  async function loadStatus() {
    const b = $("status-badge");
    try {
      const s = await api("/api/status");
      if (!s.pi || !s.pi.available) { b.textContent = "pi 运行时不可用（服务器需安装 Node 与 npm 依赖）"; b.className = "status bad"; return; }
      const ready = s.login && s.login.ready;
      const who = s.model || `${s.login ? s.login.provider : ""}（默认模型）`;
      b.textContent = `${who} · ${ready ? "已登录" : "未登录：管理员需在服务器运行 aki login"}`;
      b.className = "status " + (ready ? "ok" : "bad");
    } catch (err) { b.textContent = "状态未知：" + err.message; b.className = "status bad"; }
  }

  // ------------------------------------------------------------- sessions
  async function loadSessions() {
    state.sessions = await api("/api/sessions");
    const cur = state.sessions.find((s) => s.id === state.sid);
    if (cur) $("session-title").textContent = cur.name;  // named after its first message
    const ul = $("session-list");
    ul.replaceChildren();
    for (const s of state.sessions) {
      const li = el("li", s.id === state.sid ? "active" : "");
      if (s.busy) li.appendChild(el("span", "dot"));
      li.appendChild(el("span", "", s.name));
      li.title = s.name;
      li.addEventListener("click", () => openSession(s.id));
      ul.appendChild(li);
    }
  }
  async function newSession() {
    const s = await api("/api/sessions", { json: {} });
    await loadSessions();
    openSession(s.id);
  }
  $("new-session").addEventListener("click", newSession);
  $("delete-session").addEventListener("click", async () => {
    if (!state.sid || !confirm("删除该会话及其上传文件和结果？此操作不可恢复。")) return;
    await api(`/api/sessions/${state.sid}`, { method: "DELETE" });
    closeStream(); state.sid = null;
    $("session-title").textContent = "选择或新建一个会话";
    clearView(); $("messages").appendChild(WELCOME); $("file-groups").replaceChildren();
    setEnabled(false); $("delete-session").classList.add("hidden");
    await loadSessions();
  });

  function setEnabled(on) {
    $("input").disabled = !on; $("send").disabled = !on || state.busy;
    $("dropzone").classList.toggle("disabled", !on);
  }
  function setBusy(b) {
    state.busy = b;
    $("send").disabled = b || !state.sid;
    $("stop").classList.toggle("hidden", !b);
    let t = document.querySelector(".typing");
    if (b && !t) { t = el("div", "typing", "AKI Agent 正在思考…"); $("messages").appendChild(t); scrollDown(); }
    if (!b && t) t.remove();
  }

  function closeStream() { if (state.es) { state.es.close(); state.es = null; } }

  function clearView() {
    $("messages").replaceChildren();
    Object.assign(state, { turn: null, textBlock: null, textBuf: "", thinking: null, renderPending: false });
    state.tools.clear();
  }

  function openSession(sid) {
    closeStream();
    state.sid = sid;
    const meta = state.sessions.find((s) => s.id === sid);
    $("session-title").textContent = meta ? meta.name : "会话";
    $("delete-session").classList.remove("hidden");
    clearView();
    setEnabled(true); setBusy(false);
    document.querySelectorAll("#session-list li").forEach((li, i) => li.classList.toggle("active", state.sessions[i] && state.sessions[i].id === sid));
    loadFiles();
    const es = new EventSource(`/api/sessions/${sid}/events`);
    // The server sends "reset" before a full replay, e.g. when the page reconnects after a server restart.
    es.addEventListener("reset", () => { if (state.sid === sid) clearView(); });
    es.addEventListener("state", (e) => { if (state.sid === sid) setBusy(!!JSON.parse(e.data).busy); });
    es.onmessage = (e) => { if (state.sid === sid) handle(JSON.parse(e.data)); };
    es.onerror = () => { /* EventSource reconnects and resends Last-Event-ID */ };
    state.es = es;
    // A session that has never been used gets a short self-introduction written by the agent (once; the
    // server decides). It streams in like any answer.
    api(`/api/sessions/${sid}/intro`, { json: {} })
      .catch((err) => { if (state.sid === sid) sys("开场介绍未能生成：" + err.message, "sys error"); });
    $("input").focus();
  }

  // --------------------------------------------------------------- render
  const scrollDown = () => { const m = $("messages"); m.scrollTop = m.scrollHeight; };
  // A figure can fail to load (e.g. while the server restarts): retry a few times with a growing delay.
  function watchImage(img) {
    let tries = 0;
    img.addEventListener("error", () => {
      if (++tries > 3) return;
      setTimeout(() => {
        const u = new URL(img.src, location.href);
        u.searchParams.set("retry", String(tries));
        img.src = u.pathname + u.search;
      }, 2000 * tries);
    });
  }
  function ensureTurn() {
    if (!state.turn) { state.turn = el("div", "msg assistant"); $("messages").appendChild(state.turn); }
    return state.turn;
  }
  function rewriteLinks(root) {
    root.querySelectorAll("img").forEach((img) => {
      const src = img.getAttribute("src") || "";
      if (!/^(https?:|data:|blob:|\/)/i.test(src)) img.src = fileUrl(src.replace(/^\.\//, ""));
      img.loading = "lazy";
      watchImage(img);
    });
    root.querySelectorAll("a").forEach((a) => {
      const href = a.getAttribute("href") || "";
      if (/^(uploads|outputs|models)\//.test(href.replace(/^\.\//, ""))) a.href = fileUrl(href.replace(/^\.\//, ""));
      a.target = "_blank"; a.rel = "noopener noreferrer";
    });
  }
  function renderText() {
    state.renderPending = false;
    if (!state.textBlock) return;
    state.textBlock.innerHTML = DOMPurify.sanitize(marked.parse(state.textBuf), { FORBID_TAGS: ["style", "form", "input"] });
    rewriteLinks(state.textBlock);
    scrollDown();
  }
  function appendText(delta) {
    if (!state.textBlock) { state.textBlock = el("div", "md"); state.textBuf = ""; ensureTurn().appendChild(state.textBlock); }
    state.textBuf += delta;
    if (!state.renderPending) { state.renderPending = true; requestAnimationFrame(renderText); }
  }
  function sys(text, cls = "sys") { $("messages").appendChild(el("div", cls, text)); scrollDown(); }

  function toolCard(ev) {
    const d = el("details", "tool");
    const s = el("summary");
    const st = el("span", "state run", "⏳ 运行中");
    s.append(st, el("span", "name", ev.name));
    d.appendChild(s);
    const body = el("div", "body");
    body.appendChild(el("div", "muted small", "参数"));
    body.appendChild(el("pre", "", JSON.stringify(ev.args || {}, null, 2)));
    d.appendChild(body);
    ensureTurn().appendChild(d);
    state.tools.set(ev.id, { d, st, body });
    state.textBlock = null;
    scrollDown();
  }
  function toolDone(ev) {
    let t = state.tools.get(ev.id);
    if (!t) { toolCard({ id: ev.id, name: ev.name, args: {} }); t = state.tools.get(ev.id); }
    t.st.textContent = ev.is_error ? "✗ 出错" : "✓ 完成";
    t.st.className = "state " + (ev.is_error ? "err" : "ok");
    t.body.appendChild(el("div", "muted small", "结果" + (ev.truncated ? "（已截断）" : "")));
    t.body.appendChild(el("pre", "", ev.text || ""));
    const files = ev.files || [];
    if (files.length) {
      const thumbs = el("div", "thumbs");
      for (const f of files) {
        if (/\.(png|jpe?g)$/i.test(f)) {
          const a = el("a"); a.href = fileUrl(f); a.target = "_blank"; a.rel = "noopener";
          const img = el("img"); img.src = fileUrl(f); img.alt = f; img.loading = "lazy"; img.title = f;
          watchImage(img); a.appendChild(img); thumbs.appendChild(a);
        } else if (!/\.joblib$/i.test(f)) {
          const a = el("a", "file", "📄 " + f.split("/").pop()); a.href = fileUrl(f); thumbs.appendChild(a);
        }
      }
      if (thumbs.childElementCount) t.d.after(thumbs);  // visible even when the card is collapsed
    }
    state.textBlock = null;
    scrollDown();
  }

  function handle(ev) {
    switch (ev.kind) {
      case "user": {
        const m = el("div", "msg user"); m.appendChild(el("div", "bubble", ev.text)); $("messages").appendChild(m);
        state.turn = null; state.textBlock = null; scrollDown(); break;
      }
      case "text": appendText(ev.delta); break;
      case "thinking": {
        if (!state.thinking || !state.thinking.isConnected) {
          state.thinking = el("details", "thinking"); state.thinking.appendChild(el("summary", "", "思考过程"));
          state.thinking.appendChild(el("pre")); ensureTurn().appendChild(state.thinking); state.textBlock = null;
        }
        state.thinking.querySelector("pre").textContent += ev.delta; break;
      }
      case "tool_start": toolCard(ev); break;
      case "tool_end": toolDone(ev); break;
      case "assistant_end":
        if (state.renderPending) renderText();
        state.textBlock = null; state.thinking = null;
        // pi marks a stopped run with an error text too ("Request was aborted"); it is not a model error
        if (ev.stop === "aborted") sys("已停止：本次回答被中断（点了「停止」或服务重启），可以重新发送");
        else if (ev.error) sys("模型请求出错：" + ev.error, "sys error");
        break;
      case "busy": setBusy(true); break;
      case "idle": setBusy(false); state.turn = null; loadFiles(); loadSessions(); break;
      case "notice": sys(ev.text); break;
      case "error": sys(ev.text, "sys error"); break;
    }
  }

  // ------------------------------------------------------------- composer
  async function send() {
    const text = $("input").value.trim();
    if (!text || !state.sid || state.busy) return;
    $("input").value = "";
    try { await api(`/api/sessions/${state.sid}/messages`, { json: { text } }); }
    catch (err) { sys("发送失败：" + err.message, "sys error"); $("input").value = text; }
  }
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  });
  $("stop").addEventListener("click", () => state.sid && api(`/api/sessions/${state.sid}/abort`, { json: {} }).catch(() => {}));
  document.querySelectorAll(".quick button").forEach((b) => b.addEventListener("click", () => {
    const i = $("input"); i.value = b.dataset.prompt + i.value.replace(/^\/\w+\s*/, ""); i.focus();
  }));

  // ---------------------------------------------------------------- files
  async function loadFiles() {
    if (!state.sid) return;
    const sid = state.sid;
    const groups = await api(`/api/sessions/${sid}/files`).catch(() => null);
    if (!groups || sid !== state.sid) return;
    const wrap = $("file-groups"); wrap.replaceChildren();
    const labels = { uploads: "上传的数据", outputs: "分析结果", models: "训练的模型" };
    for (const key of ["uploads", "outputs", "models"]) {
      const items = groups[key] || [];
      const g = el("div", "file-group"); g.appendChild(el("h4", "", `${labels[key]}（${items.length}）`));
      const ul = el("ul");
      for (const f of items) {
        const li = el("li");
        const a = el("a", "", f.path.replace(/^(uploads|outputs|models)\//, "")); a.href = fileUrl(f.path);
        a.title = f.path; a.target = "_blank"; a.rel = "noopener";
        li.append(a, el("span", "size", fmtSize(f.size_bytes)));
        if (key === "uploads") {
          const del = el("button", "", "✕"); del.title = "删除";
          del.addEventListener("click", async () => {
            if (!confirm(`删除 ${f.path}？`)) return;
            await api(fileUrl(f.path), { method: "DELETE" }).catch((e) => alert(e.message)); loadFiles();
          });
          li.appendChild(del);
        }
        ul.appendChild(li);
      }
      g.appendChild(ul); wrap.appendChild(g);
    }
  }

  function upload(fileList) {
    if (!state.sid || !fileList.length) return;
    const fd = new FormData();
    for (const f of fileList) fd.append("files", f, f.name);
    const xhr = new XMLHttpRequest();
    const status = $("upload-status");
    xhr.open("POST", `/api/sessions/${state.sid}/files`);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) status.textContent = `上传中… ${Math.round(e.loaded / e.total * 100)}%`; };
    xhr.onload = () => {
      if (xhr.status === 401) { showLogin(); return; }
      try {
        const r = JSON.parse(xhr.responseText);
        if (xhr.status >= 400) { status.textContent = "上传失败：" + (r.detail || xhr.statusText); return; }
        const ok = r.saved.map((s) => s.path.replace("uploads/", "")).join("、");
        status.textContent = (ok ? `已上传：${ok}` : "") + (r.errors.length ? ` 失败：${r.errors.map((e) => e.error).join("；")}` : "");
      } catch { status.textContent = "上传失败"; }
      loadFiles();
    };
    xhr.onerror = () => { status.textContent = "上传失败（网络错误）"; };
    xhr.send(fd);
  }
  $("file-input").addEventListener("change", (e) => { upload(e.target.files); e.target.value = ""; });
  const dz = $("dropzone");
  ["dragenter", "dragover"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => upload(e.dataTransfer.files));

  // ----------------------------------------------------------------- boot
  const WELCOME = document.querySelector(".empty-hint");  // shown again when no session is selected
  async function boot() {
    const me = await fetch("/api/me", { credentials: "same-origin" }).then((r) => r.json());
    if (me.auth_enabled && !me.authenticated) { showLogin(); return; }
    showApp();
    await loadSessions();
    loadStatus();
    // Open the latest session; on a first visit start one, so the agent greets the user right away.
    if (state.sessions.length) openSession(state.sessions[0].id);
    else await newSession();
  }
  marked.setOptions({ gfm: true, breaks: false });
  boot();
})();
