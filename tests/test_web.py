"""Web backend: auth, sessions, multi-file upload, file access rules, chat over SSE (fake pi), busy/abort, history."""
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from aki_agent.web.rpc_bridge import history_from_session
from conftest import DATA

TOKEN = "test-token-xyz"


@pytest.fixture
def server(fake_pi_env, monkeypatch):
    monkeypatch.setenv("AKI_WEB_TOKEN", TOKEN)
    monkeypatch.setenv("AKI_MAX_UPLOAD_MB", "1")
    from aki_agent.web.app import create_app
    app = create_app(str(fake_pi_env / "data"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            httpx.get(base + "/healthz", trust_env=False, timeout=1)
            break
        except httpx.HTTPError:
            time.sleep(0.1)
    yield base
    srv.should_exit = True
    th.join(timeout=15)


def client(base, login=True):
    c = httpx.Client(base_url=base, timeout=30, trust_env=False)
    if login:
        assert c.post("/api/login", json={"token": TOKEN}).status_code == 200
    return c


def events_until_idle(c, sid, text_marker, timeout=30):
    """Read SSE until the 'idle' that follows the user message `text_marker`."""
    seen, out, t0 = False, [], time.time()
    with c.stream("GET", f"/api/sessions/{sid}/events") as r:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            if ev.get("kind") == "user" and ev.get("text") == text_marker:
                seen = True
            if seen:
                out.append(ev)
                if ev.get("kind") == "idle":
                    return out
            if time.time() - t0 > timeout:
                break
    raise AssertionError(f"no idle after {text_marker!r}: {out}")


def test_auth_flow(server):
    c = client(server, login=False)
    assert c.get("/api/sessions").status_code == 401
    assert c.post("/api/login", json={"token": "wrong"}).status_code == 401
    r = c.post("/api/login", json={"token": TOKEN})
    assert r.status_code == 200
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert c.get("/api/sessions").status_code == 200
    assert c.post("/api/sessions", json={}, headers={"Origin": "http://evil.example"}).status_code == 403
    c.post("/api/logout", json={})
    c.cookies.clear()
    assert c.get("/api/sessions").status_code == 401


def test_login_rate_limit(server):
    c = client(server, login=False)
    codes = [c.post("/api/login", json={"token": "bad"}).status_code for _ in range(6)]
    assert codes[:5] == [401] * 5 and codes[5] == 429


def test_upload_multiple_files_and_limits(server):
    c = client(server)
    sid = c.post("/api/sessions", json={}).json()["id"]
    files = [("files", ("a b.csv", b"x,y\n1,0\n2,1\n")), ("files", ("a b.csv", b"x,y\n3,0\n")),
             ("files", ("notes.md", "目标列 y".encode())), ("files", ("model.joblib", b"pickle")),
             ("files", ("../../evil.csv", b"x\n1\n")), ("files", ("big.csv", b"0" * (1024 * 1024 + 10)))]
    r = c.post(f"/api/sessions/{sid}/files", files=files).json()
    saved = sorted(x["path"] for x in r["saved"])
    assert saved == ["uploads/a_b.csv", "uploads/a_b_1.csv", "uploads/evil.csv", "uploads/notes.md"]
    errs = " ".join(e["error"] for e in r["errors"])
    assert "model.joblib" in errs and "1 MB" in errs
    listed = [f["path"] for f in c.get(f"/api/sessions/{sid}/files").json()["uploads"]]
    assert sorted(listed) == saved


def test_file_access_rules(server):
    c = client(server)
    sid = c.post("/api/sessions", json={}).json()["id"]
    c.post(f"/api/sessions/{sid}/files", files=[("files", ("d.csv", b"x\n1\n"))])
    assert c.get(f"/api/sessions/{sid}/files/uploads/d.csv").status_code == 200
    for bad in ["uploads%2F..%2F..%2F..%2Fsecret", ".meta.json", ".pi-sessions/x.jsonl", "uploads/missing.csv"]:
        assert c.get(f"/api/sessions/{sid}/files/{bad}").status_code == 404, bad
    assert c.delete(f"/api/sessions/{sid}/files/outputs/x.png").status_code == 400
    assert c.delete(f"/api/sessions/{sid}/files/uploads/d.csv").status_code == 200
    assert c.get("/api/sessions/" + "0" * 32 + "/files").status_code == 404
    assert c.get("/api/sessions/not-a-session/files").status_code == 404


def test_chat_over_sse_with_fake_pi(server):
    c = client(server)
    sid = c.post("/api/sessions", json={}).json()["id"]
    c.post(f"/api/sessions/{sid}/files", files=[("files", ("aki.xlsx", DATA.read_bytes()))])
    assert c.post(f"/api/sessions/{sid}/messages", json={"text": "第一条"}).json()["ok"]
    evs = events_until_idle(c, sid, "第一条")
    kinds = [e["kind"] for e in evs]
    assert "tool_start" in kinds and "tool_end" in kinds and "assistant_end" in kinds
    tool_end = next(e for e in evs if e["kind"] == "tool_end")
    assert tool_end["name"] == "list_files" and tool_end["files"] == ["outputs/viz_x/fig.png"]
    text = "".join(e["delta"] for e in evs if e["kind"] == "text")
    assert "uploads/aki.xlsx" in text and "第一条" in text          # upload note added on first prompt
    c.post(f"/api/sessions/{sid}/messages", json={"text": "第二条"})
    text2 = "".join(e["delta"] for e in events_until_idle(c, sid, "第二条") if e["kind"] == "text")
    assert "系统提示" not in text2                                    # not repeated for the same files
    meta = next(s for s in c.get("/api/sessions").json() if s["id"] == sid)
    assert meta["name"] == "第一条" and meta["running"] is True
    st = c.get("/api/status").json()
    assert st["pi"]["available"] and st["login"]["ready"]


def test_busy_rejected_and_abort(server):
    c = client(server)
    sid = c.post("/api/sessions", json={}).json()["id"]
    assert c.post(f"/api/sessions/{sid}/messages", json={"text": "SLOW job"}).status_code == 200
    assert c.post(f"/api/sessions/{sid}/messages", json={"text": "again"}).status_code == 409
    assert c.post(f"/api/sessions/{sid}/abort", json={}).status_code == 200
    evs = events_until_idle(c, sid, "SLOW job")
    assert any(e["kind"] == "assistant_end" and e.get("stop") == "aborted" for e in evs)
    assert c.post(f"/api/sessions/{sid}/messages", json={"text": "after abort"}).status_code == 200


def test_delete_session(server):
    c = client(server)
    sid = c.post("/api/sessions", json={}).json()["id"]
    c.post(f"/api/sessions/{sid}/messages", json={"text": "hi"})
    events_until_idle(c, sid, "hi")
    assert c.delete(f"/api/sessions/{sid}").status_code == 200
    assert sid not in [s["id"] for s in c.get("/api/sessions").json()]
    assert c.get(f"/api/sessions/{sid}/files").status_code == 404


def test_history_rebuilt_from_pi_session_file(tmp_path):
    lines = [
        {"type": "session", "version": 3, "id": "s", "timestamp": "t", "cwd": "."},
        {"type": "message", "id": "1", "parentId": None, "message": {"role": "system", "content": "sys"}},
        {"type": "message", "id": "2", "parentId": "1", "message": {"role": "user", "content": [
            {"type": "text", "text": "（系统提示：用户已上传以下文件：uploads/a.csv）\n\n分析一下"}]}},
        {"type": "message", "id": "3", "parentId": "2", "message": {"role": "assistant", "stopReason": "toolUse", "content": [
            {"type": "toolCall", "id": "c1", "name": "mcp__aki__viz_correlation", "arguments": {"X_path": "uploads/a.csv"}}]}},
        {"type": "message", "id": "4", "parentId": "3", "message": {"role": "toolResult", "toolCallId": "c1",
            "toolName": "mcp__aki__viz_correlation", "isError": False,
            "content": [{"type": "text", "text": '{"figure": "outputs/viz_correlation/correlation.png"}'}]}},
        {"type": "message", "id": "5", "parentId": "4", "message": {"role": "assistant", "stopReason": "stop",
            "content": [{"type": "text", "text": "完成"}]}},
    ]
    abandoned = {"type": "message", "id": "x", "parentId": "2", "message": {"role": "assistant", "content": [
        {"type": "text", "text": "abandoned branch"}]}}
    lines.insert(3, abandoned)  # a branch that is not on the path from the newest message to the root
    d = tmp_path / ".pi-sessions"
    d.mkdir()
    (d / "a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8")
    evs = history_from_session(d)
    assert all("abandoned" not in e.get("delta", "") for e in evs)
    assert [e["kind"] for e in evs] == ["user", "tool_start", "assistant_end", "tool_end", "text", "assistant_end"]
    assert evs[0]["text"] == "分析一下"
    assert evs[1]["name"] == "viz_correlation" and evs[3]["files"] == ["outputs/viz_correlation/correlation.png"]


def test_upload_note_keeps_slash_commands_first():
    """pi expands /eda, /report, /skill:x only at the very start of a message (see the real-pi test)."""
    from aki_agent.web.app import with_upload_note
    from aki_agent.web.rpc_bridge import UPLOAD_NOTE_RE
    files = ["uploads/a.csv", "uploads/b.xlsx"]
    note = "（系统提示：用户已上传以下文件：uploads/a.csv, uploads/b.xlsx）"
    assert with_upload_note("分析一下", []) == "分析一下"
    assert with_upload_note("分析一下", files) == f"{note}\n\n分析一下"
    assert with_upload_note("/eda a.csv y\n", files) == f"/eda a.csv y {note}"
    assert with_upload_note("/skill:data-exploration", files) == f"/skill:data-exploration {note}"
    # history hides the note in both places (an expanded template keeps it inside its argument text)
    assert UPLOAD_NOTE_RE.sub("", f"{note}\n\n分析一下") == "分析一下"
    assert UPLOAD_NOTE_RE.sub("", f"数据文件/目标列：a.csv y {note}\n（未指定时…）") == "数据文件/目标列：a.csv y\n（未指定时…）"


def events_until_first_idle(c, sid, timeout=30):
    out, t0 = [], time.time()
    with c.stream("GET", f"/api/sessions/{sid}/events") as r:
        for line in r.iter_lines():
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                if "kind" not in ev:  # the "reset" and "state" records
                    continue
                out.append(ev)
                if ev["kind"] == "idle":
                    return out
            if time.time() - t0 > timeout:
                break
    raise AssertionError(f"no idle: {out}")


def sse_records(c, sid, n, last_event_id=None):
    """The first n SSE records of a new connection, as {"event", "id", "data"} (data ends a record)."""
    headers = {"Last-Event-ID": last_event_id} if last_event_id else {}
    out, cur = [], {}
    with c.stream("GET", f"/api/sessions/{sid}/events", headers=headers) as r:
        for line in r.iter_lines():
            if line.startswith("event: "):
                cur["event"] = line[7:]
            elif line.startswith("id: "):
                cur["id"] = line[4:]
            elif line.startswith("data: "):
                out.append({**cur, "data": json.loads(line[6:])})
                cur = {}
                if len(out) == n:
                    return out
    return out


def test_intro_streams_once_without_a_user_message(server, monkeypatch):
    c = client(server)
    sid = c.post("/api/sessions", json={}).json()["id"]
    assert c.post(f"/api/sessions/{sid}/intro", json={}).json() == {"ok": True, "started": True}
    evs = events_until_first_idle(c, sid)
    assert not any(e["kind"] == "user" for e in evs)          # the instruction itself is not shown
    assert any(e["kind"] == "text" for e in evs)              # the agent's answer is
    assert c.post(f"/api/sessions/{sid}/intro", json={}).json()["started"] is False      # once per session
    used = c.post("/api/sessions", json={}).json()["id"]      # a session already in use gets none
    c.post(f"/api/sessions/{used}/messages", json={"text": "hi"})
    events_until_idle(c, used, "hi")
    assert c.post(f"/api/sessions/{used}/intro", json={}).json()["started"] is False
    monkeypatch.setenv("AKI_WEB_INTRO", "0")                  # switched off by configuration
    fresh = c.post("/api/sessions", json={}).json()["id"]
    assert c.post(f"/api/sessions/{fresh}/intro", json={}).json()["started"] is False


def test_events_resume_within_a_process_and_reset_after_restart(server):
    c = client(server)
    sid = c.post("/api/sessions", json={}).json()["id"]
    c.post(f"/api/sessions/{sid}/messages", json={"text": "hi"})
    events_until_idle(c, sid, "hi")
    reset, state, user = sse_records(c, sid, 3)
    assert reset["event"] == "reset" and state["event"] == "state" and user["data"]["kind"] == "user"
    epoch, seq = user["id"].split(".")
    # same server process: continue after the last id the page saw, nothing to clear
    st, nxt = sse_records(c, sid, 2, last_event_id=user["id"])
    assert st["event"] == "state" and nxt["id"] == f"{epoch}.{int(seq) + 1}"
    # an id from before a restart (other epoch): clear the page and replay everything
    reset2, _, first = sse_records(c, sid, 3, last_event_id=f"0badc0de.{seq}")
    assert reset2["event"] == "reset" and first["data"]["kind"] == "user" and first["id"] == user["id"]


def test_history_hides_the_intro_instruction(tmp_path):
    from aki_agent.web.rpc_bridge import INTRO_PROMPT
    lines = [
        {"type": "session", "version": 3, "id": "s", "timestamp": "t", "cwd": "."},
        {"type": "message", "id": "1", "parentId": None, "message": {"role": "user", "content": [
            {"type": "text", "text": INTRO_PROMPT}]}},
        {"type": "message", "id": "2", "parentId": "1", "message": {"role": "assistant", "stopReason": "stop",
            "content": [{"type": "text", "text": "你好，我是 AKI Agent"}]}},
    ]
    d = tmp_path / ".pi-sessions"
    d.mkdir()
    (d / "a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8")
    assert [e["kind"] for e in history_from_session(d)] == ["text", "assistant_end"]


def test_static_files_are_revalidated(server):
    """After a deploy, a reload must fetch the new app.js (old pages would mis-handle the new event stream)."""
    c = client(server, login=False)
    r = c.get("/static/app.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache" and r.headers.get("etag")
