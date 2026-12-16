"""Bridge between the web backend and `pi --mode rpc` (one child process per active session).

* Threads read the child's stdout (strict LF-framed JSONL, per pi docs/rpc.md) and stderr, so the
  bridge works with any asyncio event loop on Linux and Windows.
* pi events are translated into a small set of UI events (see `translate`) that are numbered,
  kept in memory for replay (SSE reconnects) and fanned out to subscribers. Event ids carry a
  per-process epoch, so a page that reconnects after a server restart gets a full replay.
* After a server restart the visible history is rebuilt from pi's session file (`history_from_session`)
  and pi is restarted with --continue, so the conversation context survives.
* PiManager caps concurrent pi processes and stops idle ones.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import itertools
import json
import logging
import os
import re
import secrets
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from .. import pi_runtime as R
from ..config import env_float, env_int

log = logging.getLogger("aki.web.rpc")
TOOL_PREFIX = f"mcp__{R.MCP_SERVER}__"
FILE_RE = re.compile(r"(?:outputs|models|uploads)/[^\s\"'\\<>|*?]+?\.(?:png|jpg|jpeg|svg|pdf|csv|json|txt|joblib)")
# The web's upload note: in front of a plain message, or (for a /command) after it, inside the arguments.
UPLOAD_NOTE_RE = re.compile(r"^（系统提示：[^）]*）\n\n| ?（系统提示：用户已上传以下文件：[^）]*）")
MAX_EVENTS = 5000
RESULT_TEXT_LIMIT = 6000
# Exit codes of a pi that was stopped by a signal (service stop/restart), as Popen or node report them.
SIGNAL_EXIT_CODES = {-2, -9, -15, 130, 137, 143}

# Sent once when a web session is first opened, so the agent introduces itself in its own words.
# The prompt is hidden from the chat, live (no "user" event) and in the rebuilt history (INTRO_MARK).
INTRO_MARK = "（系统：用户刚打开一个新会话"
INTRO_PROMPT = (
    INTRO_MARK + "，还没有上传文件或提问。请用中文做一段简短的开场白，不要调用任何工具：\n"
    "1. 一句话介绍你是谁、适合分析什么样的数据；\n"
    "2. 能做什么：按「数据探索」「建模与评估」「SHAP 解释」「报告」分组，每组一两句，只写你的工具真正能做的事；\n"
    "3. 不能做什么：例如不能执行任意代码或联网、只能读取本会话上传的文件、SHAP 只解释你自己训练的模型、"
    "不作临床诊断或治疗建议；\n"
    "4. 怎么开始：上传 CSV/Excel 后用一句话说明数据文件和目标列，或者点输入框上方的 /eda、/shap、/report。\n"
    "用 Markdown 小标题和列表排版，总长度不超过 300 字。）"
)


class BusyError(RuntimeError):
    pass


class CapacityError(RuntimeError):
    pass


def _short(name: str) -> str:
    return name[len(TOOL_PREFIX):] if name.startswith(TOOL_PREFIX) else name


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = content.get("content", [])
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return ""


def _files_in(text: str) -> list[str]:
    seen = []
    for m in FILE_RE.findall(text or ""):
        if m not in seen:
            seen.append(m)
    return seen


def _tool_end(call_id, name, is_error, text) -> dict:
    return {"kind": "tool_end", "id": call_id, "name": _short(name), "is_error": bool(is_error),
            "text": text[:RESULT_TEXT_LIMIT], "truncated": len(text) > RESULT_TEXT_LIMIT, "files": _files_in(text)}


def translate(rec: dict) -> list[dict]:
    """pi RPC event -> UI events."""
    t = rec.get("type")
    if t == "message_update":
        ev = rec.get("assistantMessageEvent") or {}
        if ev.get("type") == "text_delta":
            return [{"kind": "text", "delta": ev.get("delta", "")}]
        if ev.get("type") == "thinking_delta":
            return [{"kind": "thinking", "delta": ev.get("delta", "")}]
        return []
    if t == "message_end":
        m = rec.get("message") or {}
        if m.get("role") == "assistant":
            out = {"kind": "assistant_end", "stop": m.get("stopReason")}
            if m.get("errorMessage"):
                out["error"] = m["errorMessage"]
            return [out]
        return []
    if t == "tool_execution_start":
        return [{"kind": "tool_start", "id": rec.get("toolCallId"), "name": _short(rec.get("toolName", "")),
                 "args": rec.get("args")}]
    if t == "tool_execution_end":
        return [_tool_end(rec.get("toolCallId"), rec.get("toolName", ""), rec.get("isError"),
                          _content_text(rec.get("result")))]
    if t == "agent_start":
        return [{"kind": "busy"}]
    if t == "agent_settled":
        return [{"kind": "idle"}]
    if t in ("auto_retry_start", "auto_compaction_start"):
        return [{"kind": "notice", "text": "正在重试请求…" if t == "auto_retry_start" else "正在压缩对话上下文…"}]
    return []


def history_from_session(session_dir: Path) -> list[dict]:
    """Rebuild UI events from the newest pi session file (active branch only)."""
    files = sorted(Path(session_dir).glob("*.jsonl"), key=lambda p: p.stat().st_mtime) if Path(session_dir).is_dir() else []
    if not files:
        return []
    entries = {}
    last_msg = None
    for line in files[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("id"):
            entries[e["id"]] = e
        if e.get("type") == "message":
            last_msg = e["id"]
    chain, cur = [], last_msg
    while cur and cur in entries:
        chain.append(entries[cur])
        cur = entries[cur].get("parentId")
    events = []
    for e in reversed(chain):
        if e.get("type") != "message":
            continue
        m = e["message"]
        role = m.get("role")
        if role == "user":
            text = _content_text(m.get("content"))
            if not text.startswith(INTRO_MARK):
                events.append({"kind": "user", "text": UPLOAD_NOTE_RE.sub("", text)})
        elif role == "assistant":
            for block in m.get("content") or []:
                if block.get("type") == "text" and block.get("text"):
                    events.append({"kind": "text", "delta": block["text"]})
                elif block.get("type") == "toolCall":
                    events.append({"kind": "tool_start", "id": block.get("id"), "name": _short(block.get("name", "")),
                                   "args": block.get("arguments")})
            end = {"kind": "assistant_end", "stop": m.get("stopReason")}
            if m.get("errorMessage"):
                end["error"] = m["errorMessage"]
            events.append(end)
        elif role == "toolResult":
            events.append(_tool_end(m.get("toolCallId"), m.get("toolName", ""), m.get("isError"),
                                    _content_text(m.get("content"))))
    return events


class PiSession:
    def __init__(self, sid: str, workspace: Path, loop: asyncio.AbstractEventLoop, model: str | None = None):
        self.sid, self.workspace, self.loop, self.model = sid, Path(workspace), loop, model
        self.session_dir = self.workspace / ".pi-sessions"
        self.proc: subprocess.Popen | None = None
        self.events: deque[dict] = deque(maxlen=MAX_EVENTS)
        self.epoch = secrets.token_hex(4)  # event ids are "<epoch>.<seq>"; seq restarts with the process
        self.seq = itertools.count(1)
        self.subscribers: set[asyncio.Queue] = set()
        self.pending: dict[str, concurrent.futures.Future] = {}
        self.write_lock = threading.Lock()
        self.busy = False
        self.last_active = time.time()
        self.stderr_tail: deque[str] = deque(maxlen=50)
        for ev in history_from_session(self.session_dir):
            self._dispatch(ev)

    # ------------------------------------------------------------------ process
    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        if self.alive:
            return
        self.session_dir.mkdir(exist_ok=True)
        cmd = R.session_command(self.workspace, mode="rpc", session_dir=self.session_dir, model=self.model)
        if any(self.session_dir.glob("*.jsonl")):
            cmd.append("--continue")
        log.info("starting pi for session %s", self.sid)
        self.proc = subprocess.Popen(cmd, cwd=self.workspace, env=R.pi_env(self.workspace),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     start_new_session=(os.name != "nt"))
        threading.Thread(target=self._read_stdout, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self.proc,), daemon=True).start()

    def _read_stdout(self, proc: subprocess.Popen) -> None:
        for raw in iter(proc.stdout.readline, b""):
            line = raw.rstrip(b"\r\n")
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "response":
                fut = self.pending.pop(str(rec.get("id")), None)
                if fut and not fut.done():
                    fut.set_result(rec)
                continue
            for ev in translate(rec):
                self._emit(ev)
        code = proc.wait()
        for fut in list(self.pending.values()):
            if not fut.done():
                fut.set_exception(RuntimeError("pi exited"))
        self.pending.clear()
        if proc is self.proc:
            if code in SIGNAL_EXIT_CODES:
                self._emit({"kind": "notice", "text": "agent 进程已停止（服务重启或关闭）；再发送消息时会自动重新启动"})
            else:
                tail = " | ".join(list(self.stderr_tail)[-3:])
                self._emit({"kind": "error", "text": f"agent 进程意外退出（代码 {code}）{('：' + tail) if tail else ''}"})
            self._emit({"kind": "idle"})

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        for raw in iter(proc.stderr.readline, b""):
            text = raw.decode("utf-8", "replace").rstrip()
            if text:
                self.stderr_tail.append(text[:300])
                log.debug("pi[%s] %s", self.sid[:8], text)

    def stop(self, timeout: float = 10.0) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        self.busy = False

    # ------------------------------------------------------------------- events
    def _emit(self, ev: dict) -> None:
        self.loop.call_soon_threadsafe(self._dispatch, ev)

    def _dispatch(self, ev: dict) -> None:
        if ev["kind"] == "busy":
            self.busy = True
        elif ev["kind"] == "idle":
            self.busy = False
        self.last_active = time.time()
        ev = {"seq": next(self.seq), **ev}
        self.events.append(ev)
        for q in list(self.subscribers):
            q.put_nowait(ev)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.subscribers.discard(q)

    def replay(self, after: int = 0) -> list[dict]:
        return [e for e in self.events if e["seq"] > after]

    # ----------------------------------------------------------------- commands
    def _request(self, payload: dict, timeout: float = 60.0) -> dict:
        if not self.alive:
            raise RuntimeError("agent process is not running")
        rid = f"r{time.time_ns()}"
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.pending[rid] = fut
        data = (json.dumps({"id": rid, **payload}, ensure_ascii=False) + "\n").encode("utf-8")
        with self.write_lock:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        return fut.result(timeout=timeout)

    async def request(self, payload: dict, timeout: float = 60.0) -> dict:
        return await self.loop.run_in_executor(None, self._request, payload, timeout)

    async def prompt(self, display_text: str | None, message: str) -> dict:
        """Send `message` to pi; the chat shows `display_text` as the user's message (None: nothing)."""
        if self.busy:
            raise BusyError("agent is busy")
        self.last_active = time.time()
        if display_text is not None:
            self._dispatch({"kind": "user", "text": display_text})
        self._dispatch({"kind": "busy"})
        try:
            resp = await self.request({"type": "prompt", "message": message})
        except Exception as e:  # noqa: BLE001 - pi died or timed out: never leave the session stuck "busy"
            self._dispatch({"kind": "error", "text": f"发送失败：{e}"})
            self._dispatch({"kind": "idle"})
            raise
        if not resp.get("success"):
            self._dispatch({"kind": "error", "text": resp.get("error") or "prompt rejected"})
            self._dispatch({"kind": "idle"})
        elif (resp.get("data") or {}).get("disposition") == "handled":
            self._dispatch({"kind": "idle"})
        return resp

    async def abort(self) -> None:
        if self.alive:
            await self.request({"type": "abort"}, timeout=15)


class PiManager:
    def __init__(self, max_active: int | None = None, idle_seconds: float | None = None, model: str | None = None):
        self.max_active = max_active or max(1, env_int("AKI_MAX_PI", 4))
        self.idle_seconds = idle_seconds or max(60.0, env_float("AKI_PI_IDLE_SECONDS", 1800.0))
        self.model = model or os.environ.get("AKI_MODEL") or None
        self.sessions: dict[str, PiSession] = {}
        self.lock = asyncio.Lock()

    def get(self, sid: str, workspace: Path) -> PiSession:
        """Session object (history available) without necessarily starting pi."""
        s = self.sessions.get(sid)
        if s is None:
            s = PiSession(sid, workspace, asyncio.get_running_loop(), self.model)
            self.sessions[sid] = s
        return s

    async def ensure_started(self, sid: str, workspace: Path) -> PiSession:
        async with self.lock:
            s = self.get(sid, workspace)
            if s.alive:
                return s
            running = [x for x in self.sessions.values() if x.alive]
            if len(running) >= self.max_active:
                idle = sorted((x for x in running if not x.busy), key=lambda x: x.last_active)
                if not idle:
                    raise CapacityError("too many active agent sessions; try again later")
                await asyncio.get_running_loop().run_in_executor(None, idle[0].stop)
            await asyncio.get_running_loop().run_in_executor(None, s.start)
            return s

    async def stop(self, sid: str, forget: bool = False) -> None:
        s = self.sessions.get(sid)
        if s:
            await asyncio.get_running_loop().run_in_executor(None, s.stop)
            if forget:
                self.sessions.pop(sid, None)

    async def reap_idle_forever(self, interval: float = 60.0) -> None:
        while True:
            await asyncio.sleep(interval)
            now = time.time()
            for s in list(self.sessions.values()):
                if s.alive and not s.busy and now - s.last_active > self.idle_seconds:
                    log.info("stopping idle pi for session %s", s.sid)
                    await asyncio.get_running_loop().run_in_executor(None, s.stop)

    async def shutdown(self) -> None:
        for s in list(self.sessions.values()):
            await asyncio.get_running_loop().run_in_executor(None, s.stop)
