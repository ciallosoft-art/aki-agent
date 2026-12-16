/* AKI Agent web client: no build step; marked + DOMPurify are vendored; 100% CSP compliant. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };

  const state = {
    sid: null,
    es: null,
    busy: false,
    turn: null,
    textBlock: null,
    textBuf: "",
    thinking: null,
    tools: new Map(),
    renderPending: false,
    sessions: [],
    transcript: [],
    lbItems: [],
    lbIndex: 0,
  };

  const WELCOME = $("welcome-hint");

  // ------------------------------------------------------------------ theme & toast
  function applyTheme(theme) {
    const next = theme === "light" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("aki_theme", next); } catch { /* ignore */ }
    const icon = $("theme-icon");
    const label = $("theme-label");
    if (icon) icon.textContent = next === "dark" ? "☀" : "🌙";
    if (label) label.textContent = next === "dark" ? "浅色模式" : "深色模式";
  }

  function initTheme() {
    let saved = "dark";
    try { saved = localStorage.getItem("aki_theme") || "dark"; } catch { /* ignore */ }
    applyTheme(saved);
    $("theme-toggle").addEventListener("click", () => {
      applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
    });
  }

  function toast(msg, kind = "") {
    const root = $("toast-root");
    if (!root) return;
    const t = el("div", "toast " + kind, msg);
    root.appendChild(t);
    setTimeout(() => t.remove(), 3400);
  }

  // ------------------------------------------------------------------ drawers (mobile)
  function closeDrawers() {
    $("sidebar-panel").classList.remove("open");
    $("files-panel").classList.remove("open");
    $("drawer-backdrop").classList.add("hidden");
  }
  function openDrawer(which) {
    closeDrawers();
    $(which).classList.add("open");
    $("drawer-backdrop").classList.remove("hidden");
  }
  $("toggle-sidebar").addEventListener("click", () => openDrawer("sidebar-panel"));
  $("toggle-files").addEventListener("click", () => openDrawer("files-panel"));
  $("drawer-backdrop").addEventListener("click", closeDrawers);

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

  function fmtTime(ts) {
    if (!ts) return "";
    const diff = Math.max(0, Math.floor(Date.now() / 1000 - ts));
    if (diff < 60) return "刚刚";
    if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`;
    if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`;
    const d = new Date(ts * 1000);
    const pad = (v) => String(v).padStart(2, "0");
    return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  // ------------------------------------------------------------------ login
  function showLogin() {
    $("app-view").classList.add("hidden");
    $("login-view").classList.remove("hidden");
    $("token").focus();
  }
  function showApp() {
    $("login-view").classList.add("hidden");
    $("app-view").classList.remove("hidden");
  }

  $("toggle-token").addEventListener("click", () => {
    const inp = $("token");
    inp.type = inp.type === "password" ? "text" : "password";
    inp.focus();
  });

  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-error").textContent = "";
    const btn = $("login-submit");
    const card = $("login-form");
    card.classList.remove("shake");
    btn.disabled = true;
    try {
      await api("/api/login", { json: { token: $("token").value } });
      $("token").value = "";
      await boot();
    } catch (err) {
      $("login-error").textContent = err.message === "invalid token" ? "访问口令错误，请重试" : err.message;
      void card.offsetWidth;
      card.classList.add("shake");
    } finally {
      btn.disabled = false;
    }
  });

  $("logout").addEventListener("click", async () => {
    await api("/api/logout", { json: {} }).catch(() => {});
    location.reload();
  });

  // ------------------------------------------------------------------ status
  async function loadStatus() {
    const b = $("status-badge");
    try {
      const s = await api("/api/status");
      if (!s.pi || !s.pi.available) {
        b.textContent = "pi 运行时不可用（服务器需安装 Node 与 npm 依赖）";
        b.className = "status bad";
        return;
      }
      const ready = s.login && s.login.ready;
      const who = s.model || `${s.login ? s.login.provider : ""}（默认模型）`;
      b.textContent = `${who} · ${ready ? "已就绪" : "未登录：管理员需在服务器运行 aki login"}`;
      b.className = "status " + (ready ? "ok" : "bad");
    } catch (err) {
      b.textContent = "状态未知：" + err.message;
      b.className = "status bad";
    }
  }

  // ------------------------------------------------------------------ sessions
  function renderSessionList() {
    const q = ($("session-search").value || "").trim().toLowerCase();
    const ul = $("session-list");
    ul.replaceChildren();
    const items = q ? state.sessions.filter((s) => (s.name || "").toLowerCase().includes(q)) : state.sessions;
    if (!items.length) {
      ul.appendChild(el("li", "empty-search", q ? "未找到匹配的会话" : "暂无会话"));
      return;
    }
    for (const s of items) {
      const li = el("li", s.id === state.sid ? "active" : "");
      if (s.busy) li.appendChild(el("span", "dot"));
      else if (s.running) li.appendChild(el("span", "dot running"));
      const meta = el("div", "s-meta");
      meta.appendChild(el("span", "s-name", s.name));
      if (s.updated_at) meta.appendChild(el("span", "s-time", fmtTime(s.updated_at)));
      li.appendChild(meta);
      li.title = s.name;
      li.addEventListener("click", () => { closeDrawers(); openSession(s.id); });
      ul.appendChild(li);
    }
  }

  $("session-search").addEventListener("input", renderSessionList);

  async function loadSessions() {
    state.sessions = await api("/api/sessions");
    const cur = state.sessions.find((s) => s.id === state.sid);
    if (cur) $("session-title").textContent = cur.name;
    renderSessionList();
  }

  async function newSession() {
    const s = await api("/api/sessions", { json: {} });
    await loadSessions();
    closeDrawers();
    openSession(s.id);
  }
  $("new-session").addEventListener("click", newSession);

  $("delete-session").addEventListener("click", async () => {
    if (!state.sid || !confirm("删除该会话及其上传文件和结果？此操作不可恢复。")) return;
    await api(`/api/sessions/${state.sid}`, { method: "DELETE" });
    closeStream();
    state.sid = null;
    $("session-title").textContent = "选择或新建一个会话";
    clearView();
    $("file-groups").replaceChildren();
    $("workspace-stats").textContent = "0 文件";
    $("upload-count-pill").classList.add("hidden");
    setEnabled(false);
    setBusy(false);
    $("delete-session").classList.add("hidden");
    $("export-chat").classList.add("hidden");
    await loadSessions();
    toast("会话已删除");
  });

  function setEnabled(on) {
    $("input").disabled = !on;
    $("send").disabled = !on || state.busy;
    $("dropzone").classList.toggle("disabled", !on);
  }

  function setBusy(b) {
    state.busy = b;
    $("send").disabled = b || !state.sid;
    $("stop").classList.toggle("hidden", !b);

    const pill = $("agent-state-pill");
    const pillText = $("agent-state-text");
    if (pill && pillText) {
      pill.className = "agent-pill " + (b ? "busy" : "idle");
      pillText.textContent = b ? "推理分析中" : (state.sid ? "已就绪" : "待命");
    }

    let t = document.querySelector(".typing");
    if (b && !t) {
      t = el("div", "typing");
      const eq = el("span", "eq-bars");
      eq.append(el("i"), el("i"), el("i"));
      t.append(eq, el("span", "", "AKI Agent 正在深度思考与调度工具…"));
      $("messages").appendChild(t);
      scrollDown(true);
    }
    if (!b && t) t.remove();
  }

  function closeStream() {
    if (state.es) { state.es.close(); state.es = null; }
  }

  function clearView() {
    $("messages").replaceChildren();
    if (WELCOME) $("messages").appendChild(WELCOME);
    Object.assign(state, {
      turn: null,
      textBlock: null,
      textBuf: "",
      thinking: null,
      renderPending: false,
      transcript: [],
    });
    state.tools.clear();
    $("export-chat").classList.add("hidden");
  }

  function hideWelcome() {
    if (WELCOME && WELCOME.parentNode === $("messages")) WELCOME.remove();
  }

  function openSession(sid) {
    closeStream();
    state.sid = sid;
    const meta = state.sessions.find((s) => s.id === sid);
    $("session-title").textContent = meta ? meta.name : "会话";
    $("delete-session").classList.remove("hidden");
    clearView();
    setEnabled(true);
    setBusy(false);
    renderSessionList();
    loadFiles();

    const es = new EventSource(`/api/sessions/${sid}/events`);
    es.addEventListener("reset", () => { if (state.sid === sid) clearView(); });
    es.addEventListener("state", (e) => { if (state.sid === sid) setBusy(!!JSON.parse(e.data).busy); });
    es.onmessage = (e) => { if (state.sid === sid) handle(JSON.parse(e.data)); };
    es.onerror = () => { /* EventSource reconnects automatically */ };
    state.es = es;

    api(`/api/sessions/${sid}/intro`, { json: {} })
      .catch((err) => { if (state.sid === sid) sys("开场介绍未能生成：" + err.message, "sys error"); });
    $("input").focus();
  }

  // ------------------------------------------------------------------ lightbox
  function showLightboxItem(index) {
    if (!state.lbItems.length) return;
    state.lbIndex = (index + state.lbItems.length) % state.lbItems.length;
    const item = state.lbItems[state.lbIndex];
    const img = $("lb-img");
    img.classList.remove("zoomed");
    $("lb-zoom").textContent = "🔍 放大";
    img.src = item.src;
    img.alt = item.title;
    $("lb-title").textContent = item.title || "图表预览";
    $("lb-counter").textContent = state.lbItems.length > 1 ? `${state.lbIndex + 1} / ${state.lbItems.length}` : "";
    $("lb-download").href = item.src;
    $("lb-prev").classList.toggle("hidden", state.lbItems.length <= 1);
    $("lb-next").classList.toggle("hidden", state.lbItems.length <= 1);
  }

  // One entry per figure. A chart appears both as a tool-card thumbnail and in the answer text, and its URL
  // can be relative (thumbnails, file list) or absolute (img.src), or carry ?retry= after a failed load:
  // compare images by their same-origin path and query without that parameter.
  function imageKey(src) {
    try {
      const u = new URL(src, location.href);
      u.searchParams.delete("retry");
      return u.origin === location.origin ? u.pathname + u.search : u.href;
    } catch {
      return src;
    }
  }
  function fileNameOf(key) {
    const last = key.split("?")[0].split("/").pop() || "";
    try { return decodeURIComponent(last); } catch { return last; }
  }

  function openLightbox(src, title, customItems = null) {
    const found = customItems || [...document.querySelectorAll("#messages .md img, #messages .thumb-card img")]
      .map((im) => ({ src: im.src, title: im.alt }));
    const items = [];
    const position = new Map();  // image key -> index in items
    for (const it of found) {
      const key = imageKey(it.src);
      if (position.has(key)) continue;
      position.set(key, items.length);
      items.push({ src: key, title: it.title || fileNameOf(key) });
    }
    const key = imageKey(src);
    let idx = position.get(key);
    if (idx === undefined) { items.unshift({ src: key, title: title || fileNameOf(key) }); idx = 0; }
    state.lbItems = items;
    $("lightbox").classList.remove("hidden");
    showLightboxItem(idx);
  }

  function closeLightbox() {
    $("lightbox").classList.add("hidden");
    $("lb-img").src = "";
  }

  $("lb-close").addEventListener("click", closeLightbox);
  $("lb-prev").addEventListener("click", () => showLightboxItem(state.lbIndex - 1));
  $("lb-next").addEventListener("click", () => showLightboxItem(state.lbIndex + 1));
  $("lb-zoom").addEventListener("click", () => {
    const z = $("lb-img").classList.toggle("zoomed");
    $("lb-zoom").textContent = z ? "🔎 还原" : "🔍 放大";
  });
  $("lb-img").addEventListener("click", () => $("lb-zoom").click());
  $("lb-stage").addEventListener("click", (e) => { if (e.target === $("lb-stage")) closeLightbox(); });
  document.addEventListener("keydown", (e) => {
    if ($("lightbox").classList.contains("hidden")) return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") showLightboxItem(state.lbIndex - 1);
    else if (e.key === "ArrowRight") showLightboxItem(state.lbIndex + 1);
  });

  // ------------------------------------------------------------------ render
  function isNearBottom() {
    const m = $("messages");
    return m.scrollHeight - m.scrollTop - m.clientHeight < 140;
  }
  function scrollDown(force = false) {
    const m = $("messages");
    if (force || isNearBottom()) m.scrollTop = m.scrollHeight;
  }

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
    hideWelcome();
    if (!state.turn) {
      state.turn = el("div", "msg assistant");
      const typing = document.querySelector(".typing");
      if (typing) $("messages").insertBefore(state.turn, typing);
      else $("messages").appendChild(state.turn);
    }
    return state.turn;
  }

  function enhanceMarkdownDOM(root) {
    root.querySelectorAll("img").forEach((img) => {
      const src = img.getAttribute("src") || "";
      if (!/^(https?:|data:|blob:|\/)/i.test(src)) img.src = fileUrl(src.replace(/^\.\//, ""));
      img.loading = "lazy";
      watchImage(img);
      img.title = "点击放大查看图表";
      img.addEventListener("click", () => openLightbox(img.src, img.alt || img.src.split("/").pop()));
    });

    root.querySelectorAll("a").forEach((a) => {
      const href = a.getAttribute("href") || "";
      if (/^(uploads|outputs|models)\//.test(href.replace(/^\.\//, ""))) a.href = fileUrl(href.replace(/^\.\//, ""));
      a.target = "_blank";
      a.rel = "noopener noreferrer";
    });

    root.querySelectorAll("table").forEach((tbl) => {
      if (tbl.parentElement && tbl.parentElement.classList.contains("table-wrap")) return;
      const wrap = el("div", "table-wrap");
      tbl.parentNode.insertBefore(wrap, tbl);
      wrap.appendChild(tbl);
    });

    root.querySelectorAll("pre").forEach((pre) => {
      if (pre.parentElement && pre.parentElement.classList.contains("code-block")) return;
      const code = pre.querySelector("code");
      const cls = code ? (code.className || "") : "";
      const match = cls.match(/language-([\w-]+)/);
      const lang = match ? match[1] : "text";
      const box = el("div", "code-block");
      const head = el("div", "code-head");
      head.appendChild(el("span", "", lang));
      const copy = el("button", "copy-btn", "复制");
      copy.type = "button";
      copy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(pre.textContent || "");
          copy.textContent = "已复制 ✓";
          setTimeout(() => { copy.textContent = "复制"; }, 1600);
        } catch {
          toast("复制失败，请手动选中复制", "err");
        }
      });
      head.appendChild(copy);
      pre.parentNode.insertBefore(box, pre);
      box.append(head, pre);
    });
  }

  function renderText() {
    state.renderPending = false;
    if (!state.textBlock) return;
    const stick = isNearBottom();
    state.textBlock.innerHTML = DOMPurify.sanitize(marked.parse(state.textBuf), {
      FORBID_TAGS: ["style", "form", "input"],
      FORBID_ATTR: ["style"],
    });
    enhanceMarkdownDOM(state.textBlock);
    if (stick) scrollDown(true);
  }

  function appendText(delta) {
    if (!state.textBlock) {
      state.textBlock = el("div", "md");
      state.textBuf = "";
      ensureTurn().appendChild(state.textBlock);
    }
    state.textBuf += delta;
    if (!state.renderPending) {
      state.renderPending = true;
      requestAnimationFrame(renderText);
    }
  }

  function sys(text, cls = "sys") {
    $("messages").appendChild(el("div", cls, text));
    scrollDown(true);
  }

  function toolCategory(name) {
    if (name === "list_files" || name === "read_text") return { tag: "FILE", cls: "cat-file" };
    if (name === "train_model") return { tag: "MODEL", cls: "cat-model" };
    if (name && name.startsWith("viz_shap_")) return { tag: "SHAP", cls: "cat-shap" };
    return { tag: "EDA", cls: "cat-eda" };
  }

  function toolCard(ev) {
    const cat = toolCategory(ev.name);
    const d = el("details", `tool ${cat.cls}`);
    const s = el("summary");
    const pill = el("span", "cat-pill", cat.tag);
    const nm = el("span", "name", ev.name);
    const st = el("span", "state run", "⏳ 运行中");
    const chev = el("span", "chevron", "▸");
    s.append(pill, nm, st, chev);
    d.appendChild(s);

    const body = el("div", "body");
    body.appendChild(el("div", "muted small", "调用参数"));
    body.appendChild(el("pre", "", JSON.stringify(ev.args || {}, null, 2)));
    d.appendChild(body);

    ensureTurn().appendChild(d);
    state.tools.set(ev.id, { d, st, body });
    state.textBlock = null;
    scrollDown(true);
  }

  function toolDone(ev) {
    let t = state.tools.get(ev.id);
    if (!t) {
      toolCard({ id: ev.id, name: ev.name, args: {} });
      t = state.tools.get(ev.id);
    }
    if (ev.is_error) t.d.classList.add("is-err");
    t.st.textContent = ev.is_error ? "✗ 出错" : "✓ 完成";
    t.st.className = "state " + (ev.is_error ? "err" : "ok");
    t.body.appendChild(el("div", "muted small", "返回结果" + (ev.truncated ? "（已截断）" : "")));
    t.body.appendChild(el("pre", "", ev.text || ""));

    const files = ev.files || [];
    if (files.length) {
      const thumbs = el("div", "thumbs");
      for (const f of files) {
        if (/\.(png|jpe?g)$/i.test(f)) {
          const card = el("div", "thumb-card");
          const wrap = el("div", "thumb-img-wrap");
          const img = el("img");
          const url = fileUrl(f);
          const name = f.split("/").pop();
          img.src = url;
          img.alt = name;
          img.loading = "lazy";
          img.title = f;
          watchImage(img);
          wrap.addEventListener("click", () => openLightbox(url, f));
          wrap.appendChild(img);

          const foot = el("div", "thumb-foot");
          foot.appendChild(el("span", "", name));
          const dl = el("a", "", "下载");
          dl.href = url;
          dl.target = "_blank";
          dl.rel = "noopener noreferrer";
          dl.setAttribute("download", name);
          foot.appendChild(dl);

          card.append(wrap, foot);
          thumbs.appendChild(card);
        } else if (!/\.joblib$/i.test(f)) {
          const a = el("a", "file", "📄 " + f.split("/").pop());
          a.href = fileUrl(f);
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          thumbs.appendChild(a);
        }
      }
      if (thumbs.childElementCount) t.d.after(thumbs);
    }
    state.textBlock = null;
    scrollDown(true);
  }

  function recordTranscript(ev) {
    if (ev.kind === "user") {
      state.transcript.push({ role: "user", text: ev.text });
    } else if (ev.kind === "text") {
      const last = state.transcript[state.transcript.length - 1];
      if (last && last.role === "assistant") last.text += ev.delta;
      else state.transcript.push({ role: "assistant", text: ev.delta });
    } else if (ev.kind === "tool_end") {
      state.transcript.push({ role: "tool", name: ev.name, files: ev.files || [], error: ev.is_error });
    }
    if (state.transcript.length > 0) $("export-chat").classList.remove("hidden");
  }

  function handle(ev) {
    recordTranscript(ev);
    switch (ev.kind) {
      case "user": {
        hideWelcome();
        const m = el("div", "msg user");
        m.appendChild(el("div", "bubble", ev.text));
        $("messages").appendChild(m);
        state.turn = null;
        state.textBlock = null;
        scrollDown(true);
        break;
      }
      case "text":
        appendText(ev.delta);
        break;
      case "thinking": {
        if (!state.thinking || !state.thinking.isConnected) {
          state.thinking = el("details", "thinking");
          state.thinking.appendChild(el("summary", "", "💭 深度推理过程"));
          state.thinking.appendChild(el("pre"));
          ensureTurn().appendChild(state.thinking);
          state.textBlock = null;
        }
        state.thinking.querySelector("pre").textContent += ev.delta;
        break;
      }
      case "tool_start":
        toolCard(ev);
        break;
      case "tool_end":
        toolDone(ev);
        break;
      case "assistant_end":
        if (state.renderPending) renderText();
        state.textBlock = null;
        state.thinking = null;
        if (ev.stop === "aborted") sys("已停止：本次回答被中断（点了「停止」或服务重启），可以重新发送");
        else if (ev.error) sys("模型请求出错：" + ev.error, "sys error");
        break;
      case "busy":
        setBusy(true);
        break;
      case "idle":
        setBusy(false);
        state.turn = null;
        loadFiles();
        loadSessions();
        break;
      case "notice":
        sys(ev.text);
        break;
      case "error":
        sys(ev.text, "sys error");
        break;
    }
  }

  // ------------------------------------------------------------------ export chat
  $("export-chat").addEventListener("click", () => {
    if (!state.transcript.length) return;
    const title = $("session-title").textContent || "AKI-Analysis";
    const lines = [`# ${title}\n`, `导出时间：${new Date().toLocaleString()}\n`];
    for (const item of state.transcript) {
      if (item.role === "user") {
        lines.push(`\n## 用户\n\n${item.text}\n`);
      } else if (item.role === "assistant") {
        lines.push(`\n## AKI Agent\n\n${item.text}\n`);
      } else if (item.role === "tool") {
        const filesNote = item.files.length ? ` -> 产出：${item.files.join(", ")}` : "";
        lines.push(`\n> [工具] \`${item.name}\` ${item.error ? "出错" : "完成"}${filesNote}\n`);
      }
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${title.replace(/[\\/:*?"<>|]/g, "_").slice(0, 40) || "aki-report"}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    toast("已导出 Markdown 对话报告", "ok");
  });

  // ------------------------------------------------------------------ composer
  function autoResizeInput() {
    const inp = $("input");
    inp.classList.toggle("expanded", inp.value.includes("\n") || inp.value.length > 90);
  }

  async function send() {
    const inp = $("input");
    const text = inp.value.trim();
    if (!text || !state.sid || state.busy) return;
    inp.value = "";
    autoResizeInput();
    try {
      await api(`/api/sessions/${state.sid}/messages`, { json: { text } });
    } catch (err) {
      sys("发送失败：" + err.message, "sys error");
      inp.value = text;
      autoResizeInput();
    }
  }

  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });
  $("input").addEventListener("input", autoResizeInput);
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      send();
    }
  });
  $("stop").addEventListener("click", () => {
    if (state.sid) api(`/api/sessions/${state.sid}/abort`, { json: {} }).catch(() => {});
  });

  document.querySelectorAll(".quick button").forEach((b) => {
    b.addEventListener("click", () => {
      const i = $("input");
      if (i.disabled) return;
      i.value = b.dataset.prompt + i.value.replace(/^\/\w+\s*/, "");
      autoResizeInput();
      i.focus();
    });
  });

  document.querySelectorAll(".chip-btn[data-fill]").forEach((b) => {
    b.addEventListener("click", () => {
      const i = $("input");
      if (i.disabled) return;
      i.value = b.dataset.fill;
      autoResizeInput();
      i.focus();
    });
  });

  // ------------------------------------------------------------------ files
  function fileBadgeInfo(path) {
    const low = path.toLowerCase();
    if (/\.(png|jpe?g|svg)$/.test(low)) return { text: "IMG", cls: "img", isImg: true };
    if (/\.joblib$/.test(low)) return { text: "MDL", cls: "mdl", isImg: false };
    if (/\.(xlsx|xls)$/.test(low)) return { text: "XLS", cls: "", isImg: false };
    if (/\.(csv|tsv)(\.gz)?$/.test(low)) return { text: "CSV", cls: "", isImg: false };
    return { text: "DOC", cls: "", isImg: false };
  }

  async function loadFiles() {
    if (!state.sid) return;
    const sid = state.sid;
    const groups = await api(`/api/sessions/${sid}/files`).catch(() => null);
    if (!groups || sid !== state.sid) return;

    const wrap = $("file-groups");
    wrap.replaceChildren();
    const labels = { uploads: "上传的数据集", outputs: "分析与可视化结果", models: "已训练模型" };
    let totalCount = 0;
    let totalBytes = 0;

    const outputImages = (groups.outputs || [])
      .filter((f) => /\.(png|jpe?g)$/i.test(f.path))
      .map((f) => ({ src: fileUrl(f.path), title: f.path }));

    for (const key of ["uploads", "outputs", "models"]) {
      const items = groups[key] || [];
      totalCount += items.length;
      for (const f of items) totalBytes += f.size_bytes || 0;

      const g = el("div", "file-group");
      const h = el("h4");
      h.append(el("span", "", labels[key]), el("span", "", String(items.length)));
      g.appendChild(h);

      if (!items.length) {
        g.appendChild(el("div", "file-empty", "暂无文件"));
      } else {
        const ul = el("ul");
        for (const f of items) {
          const li = el("li");
          const badge = fileBadgeInfo(f.path);
          li.appendChild(el("span", "file-badge " + badge.cls, badge.text));

          const a = el("a", "", f.path.replace(/^(uploads|outputs|models)\//, ""));
          a.href = fileUrl(f.path);
          a.title = f.path;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          li.append(a, el("span", "size", fmtSize(f.size_bytes)));

          if (badge.isImg && /\.(png|jpe?g)$/i.test(f.path)) {
            const view = el("button", "", "👁");
            view.type = "button";
            view.title = "大图预览";
            view.addEventListener("click", () => openLightbox(fileUrl(f.path), f.path, outputImages));
            li.appendChild(view);
          }

          if (key === "uploads") {
            const del = el("button", "del-btn", "✕");
            del.type = "button";
            del.title = "删除";
            del.addEventListener("click", async () => {
              if (!confirm(`删除 ${f.path}？`)) return;
              await api(fileUrl(f.path), { method: "DELETE" }).catch((e) => toast(e.message, "err"));
              loadFiles();
            });
            li.appendChild(del);
          }
          ul.appendChild(li);
        }
        g.appendChild(ul);
      }
      wrap.appendChild(g);
    }

    $("workspace-stats").textContent = totalCount ? `${totalCount} 文件 · ${fmtSize(totalBytes)}` : "0 文件";
    const upCount = (groups.uploads || []).length;
    const pill = $("upload-count-pill");
    if (upCount > 0) {
      pill.textContent = `已挂载 ${upCount} 份数据`;
      pill.classList.remove("hidden");
    } else {
      pill.classList.add("hidden");
    }
  }

  function upload(fileList) {
    if (!state.sid || !fileList || !fileList.length) return;
    const fd = new FormData();
    for (const f of fileList) fd.append("files", f, f.name);
    const xhr = new XMLHttpRequest();
    const status = $("upload-status");
    const prog = $("upload-progress");
    prog.value = 0;
    prog.classList.remove("hidden");

    xhr.open("POST", `/api/sessions/${state.sid}/files`);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        const pct = Math.round((e.loaded / e.total) * 100);
        prog.value = pct;
        status.textContent = `正在上传… ${pct}%`;
      }
    };
    xhr.onload = () => {
      prog.classList.add("hidden");
      if (xhr.status === 401) { showLogin(); return; }
      try {
        const r = JSON.parse(xhr.responseText);
        if (xhr.status >= 400) {
          status.textContent = "上传失败：" + (r.detail || xhr.statusText);
          toast(status.textContent, "err");
          return;
        }
        const ok = r.saved.map((s) => s.path.replace("uploads/", "")).join("、");
        status.textContent = (ok ? `已上传：${ok}` : "") + (r.errors.length ? ` 失败：${r.errors.map((e) => e.error).join("；")}` : "");
        if (ok) toast(`已上传：${ok}`, "ok");
        if (r.errors.length) toast(r.errors.map((e) => e.error).join("；"), "err");
      } catch {
        status.textContent = "上传失败";
        toast("上传失败", "err");
      }
      loadFiles();
    };
    xhr.onerror = () => {
      prog.classList.add("hidden");
      status.textContent = "上传失败（网络错误）";
      toast("上传失败（网络错误）", "err");
    };
    xhr.send(fd);
  }

  $("file-input").addEventListener("change", (e) => { upload(e.target.files); e.target.value = ""; });

  const dz = $("dropzone");
  ["dragenter", "dragover"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => upload(e.dataTransfer.files));

  // Also allow dragging files directly onto the main chat stage when a session is open
  const chatStage = $("chat-stage");
  const overlay = $("chat-drop-overlay");
  let dragDepth = 0;
  chatStage.addEventListener("dragenter", (e) => {
    if (!state.sid || !e.dataTransfer || !Array.from(e.dataTransfer.types).includes("Files")) return;
    e.preventDefault();
    dragDepth++;
    overlay.classList.remove("hidden");
  });
  chatStage.addEventListener("dragover", (e) => {
    if (!state.sid || !e.dataTransfer || !Array.from(e.dataTransfer.types).includes("Files")) return;
    e.preventDefault();
  });
  chatStage.addEventListener("dragleave", (e) => {
    if (!state.sid) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) overlay.classList.add("hidden");
  });
  chatStage.addEventListener("drop", (e) => {
    dragDepth = 0;
    overlay.classList.add("hidden");
    if (!state.sid || !e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    upload(e.dataTransfer.files);
  });

  // ------------------------------------------------------------------ boot
  async function boot() {
    const me = await fetch("/api/me", { credentials: "same-origin" }).then((r) => r.json());
    if (me.version && $("app-version")) $("app-version").textContent = "v" + me.version;
    if (me.auth_enabled && !me.authenticated) { showLogin(); return; }
    showApp();
    await loadSessions();
    loadStatus();
    if (state.sessions.length) openSession(state.sessions[0].id);
    else await newSession();
  }

  initTheme();
  marked.setOptions({ gfm: true, breaks: false });
  boot();
})();
