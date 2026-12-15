"""Scripted OpenAI-compatible chat-completions server for end-to-end tests (no real LLM needed).

pi talks to it through a `models.json` provider (api "openai-completions"). Script per user turn:
  1. no tool result yet        -> call the tool whose name ends with "list_files"
  2. after list_files          -> call "...preview_table" on the first uploaded table (if any)
  3. otherwise                 -> final text containing "FAKE-LLM-DONE" and a short echo of the last tool result
Every request body is appended (one JSON per line) to $FAKE_LLM_LOG when set, so tests can assert
which tools pi declared to the model.

Usage: python tests/fake_llm.py --port 18999
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DONE_MARK = "FAKE-LLM-DONE"


def _tool_named(tools, suffix):
    for t in tools or []:
        name = (t.get("function") or {}).get("name", "")
        if name.endswith(suffix):
            return name
    return None


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def decide(body: dict) -> dict:
    msgs = body.get("messages", [])
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    after = msgs[last_user + 1:]
    tool_msgs = [m for m in after if m.get("role") == "tool"]
    tools = body.get("tools", [])
    user_text = _text(msgs[last_user].get("content")) if last_user >= 0 else ""
    if "[plot]" in user_text:  # figure + markdown script (used for UI checks)
        if not tool_msgs and _tool_named(tools, "viz_correlation"):
            m = re.search(r"uploads/[^\s,，）)]+\.(?:csv|xlsx|xls)", user_text)
            return {"tool": _tool_named(tools, "viz_correlation"),
                    "args": {"X_path": m.group(0) if m else "uploads/aki.xlsx", "features": "X_27,X_28,X_29,X_30,X_31"}}
        fig = re.search(r'"figure":\s*"([^"]+\.png)"', _text(tool_msgs[-1].get("content"))) if tool_msgs else None
        return {"text": f"## 相关性分析\n\n| 特征 | 说明 |\n|---|---|\n| X_27 | 数值特征 |\n| X_28 | 数值特征 |\n\n"
                        f"![相关性热图]({fig.group(1) if fig else 'outputs/missing.png'})\n\n{DONE_MARK}"}
    if not tool_msgs:
        name = _tool_named(tools, "list_files")
        if name:
            return {"tool": name, "args": {}}
    elif len(tool_msgs) == 1:
        listing = _text(tool_msgs[0].get("content"))
        m = re.search(r'"path":\s*"(uploads/[^"]+\.(?:csv|xlsx|xls|tsv))"', listing)
        name = _tool_named(tools, "preview_table")
        if m and name:
            return {"tool": name, "args": {"data_path": m.group(1), "n_preview": 2}}
    last = _text(tool_msgs[-1].get("content")) if tool_msgs else ""
    return {"text": f"{DONE_MARK}: tools={len(tool_msgs)}; last={last[:120]!r}"}


class Handler(BaseHTTPRequestHandler):
    counter = 0
    lock = threading.Lock()

    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json({"object": "list", "data": [{"id": "fake-model", "object": "model"}]})
        else:
            self._json({"ok": True})

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        log = os.environ.get("FAKE_LLM_LOG")
        if log:
            with self.lock, open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(body, ensure_ascii=False) + "\n")
        with self.lock:
            Handler.counter += 1
            cid = f"chatcmpl-{Handler.counter}"
        d = decide(body)
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        if "tool" in d:
            delta = {"role": "assistant", "content": None, "tool_calls": [{
                "index": 0, "id": f"call_{Handler.counter}", "type": "function",
                "function": {"name": d["tool"], "arguments": json.dumps(d["args"])}}]}
            finish, message = "tool_calls", {"role": "assistant", "content": None,
                                             "tool_calls": [dict(delta["tool_calls"][0])]}
        else:
            delta = {"role": "assistant", "content": d["text"]}
            finish, message = "stop", {"role": "assistant", "content": d["text"]}
        if not body.get("stream"):
            for tc in message.get("tool_calls") or []:
                tc.pop("index", None)
            self._json({"id": cid, "object": "chat.completion", "created": 0, "model": body.get("model"),
                        "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        base = {"id": cid, "object": "chat.completion.chunk", "created": 0, "model": body.get("model")}
        for chunk in ({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}):
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start(port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def models_json(port: int) -> dict:
    return {"providers": {"fake": {"baseUrl": f"http://127.0.0.1:{port}/v1", "api": "openai-completions",
                                   "apiKey": "fake-key", "models": [{"id": "fake-model", "name": "Fake model",
                                                                     "contextWindow": 32000, "maxTokens": 4096}]}}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18999)
    a = ap.parse_args()
    srv, port = start(a.port)
    print(f"fake LLM on http://127.0.0.1:{port}/v1", flush=True)
    threading.Event().wait()
