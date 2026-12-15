"""Minimal stand-in for `pi` used by the web tests (no Node.js, no LLM).

Understands:
  fake_pi.py ... --version                 -> prints 1.10.0-fake
  fake_pi.py ... auth check ... --json     -> prints a ready status
  fake_pi.py ... --mode rpc                -> JSONL RPC: prompt / abort / get_state
On `prompt` it emits the event sequence of a real run with one fake tool call. The assistant text
echoes the received message (so tests can see the upload note). If the message contains "SLOW",
the run waits up to 3 s (abortable) before finishing.
"""
from __future__ import annotations

import json
import sys
import threading
import time

args = sys.argv[1:]
if "--version" in args:
    print("1.10.0-fake")
    sys.exit(0)
if "auth" in args and "check" in args:
    print(json.dumps({"status": "ready", "provider": "fake", "authType": "api_key"}))
    sys.exit(0)
if "--mode" not in args or args[args.index("--mode") + 1] != "rpc":
    print("fake pi: only --mode rpc is supported", file=sys.stderr)
    sys.exit(2)

lock = threading.Lock()
aborted = threading.Event()
busy = threading.Event()


def out(obj):
    with lock:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def run(message: str):
    busy.set()
    aborted.clear()
    out({"type": "agent_start"})
    out({"type": "turn_start"})
    out({"type": "tool_execution_start", "toolCallId": "c1", "toolName": "mcp__aki__list_files", "args": {}})
    out({"type": "tool_execution_end", "toolCallId": "c1", "toolName": "mcp__aki__list_files", "isError": False,
         "result": {"content": [{"type": "text", "text": '{"files": [{"path": "outputs/viz_x/fig.png"}]}'}]}})
    if "SLOW" in message:
        for _ in range(30):
            if aborted.is_set():
                break
            time.sleep(0.1)
    if aborted.is_set():
        out({"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "aborted"}})
    else:
        for part in ("ECHO: ", message):
            out({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": part}})
        out({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "ECHO"}],
                                                 "stopReason": "stop"}})
    out({"type": "agent_end"})
    out({"type": "agent_settled"})
    busy.clear()


for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    cmd = json.loads(raw)
    rid, typ = cmd.get("id"), cmd.get("type")
    if typ == "prompt":
        if busy.is_set():
            out({"id": rid, "type": "response", "command": "prompt", "success": False, "error": "busy"})
            continue
        out({"id": rid, "type": "response", "command": "prompt", "success": True, "data": {"disposition": "started"}})
        threading.Thread(target=run, args=(cmd.get("message", ""),), daemon=True).start()
    elif typ == "abort":
        aborted.set()
        out({"id": rid, "type": "response", "command": "abort", "success": True})
    elif typ == "get_state":
        out({"id": rid, "type": "response", "command": "get_state", "success": True,
             "data": {"isStreaming": busy.is_set()}})
    else:
        out({"id": rid, "type": "response", "command": typ, "success": False, "error": "unsupported"})
