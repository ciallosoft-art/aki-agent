"""FastAPI web UI: shared-token login, per-session workspaces, multi-file upload, SSE chat over pi RPC."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from .. import pi_runtime as R
from ..tools.workspace import WorkspaceError
from . import auth
from .rpc_bridge import INTRO_PROMPT, BusyError, CapacityError, PiManager
from .sessions import SessionStore, UploadError

log = logging.getLogger("aki.web")
STATIC = Path(__file__).resolve().parent / "static"
INLINE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
       "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
       "form-action 'self'")


class LoginBody(BaseModel):
    token: str = Field(max_length=4096)


class SessionBody(BaseModel):
    name: str = Field(default="", max_length=80)


class MessageBody(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


def with_upload_note(text: str, files: list[str]) -> str:
    """Tell the agent which files were uploaded since its last message.

    pi expands /template and /skill:name commands only when the message starts with "/", so for a
    command the note goes after it (joined by a space), where it becomes part of the command's arguments.
    """
    if not files:
        return text
    note = f"（系统提示：用户已上传以下文件：{', '.join(files)}）"
    if text.startswith("/"):
        return f"{text.rstrip()} {note}"
    return f"{note}\n\n{text}"


def create_app(data_dir: str | None = None) -> FastAPI:
    store = SessionStore(data_dir or os.environ.get("AKI_DATA_DIR", "./data"))
    limiter = auth.LoginRateLimiter()
    status_cache: dict = {"at": 0.0, "value": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pi = PiManager()
        reaper = asyncio.create_task(app.state.pi.reap_idle_forever())
        try:
            R.ensure_agent_home()
        except Exception:  # noqa: BLE001
            log.exception("could not prepare agent home")
        yield
        reaper.cancel()
        await app.state.pi.shutdown()

    app = FastAPI(title="AKI Agent", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)

    # ------------------------------------------------------------- middleware
    @app.middleware("http")
    async def security(request: Request, call_next):
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host", ""):
                return JSONResponse({"detail": "cross-origin request rejected"}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/static/"):  # revalidate (ETag), so a deploy reaches open browsers
            response.headers.setdefault("Cache-Control", "no-cache")
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    def require_auth(request: Request) -> None:
        if not auth.verify_cookie(request.cookies.get(auth.COOKIE)):
            raise HTTPException(status_code=401, detail="login required")

    def session_dir(sid: str) -> Path:
        try:
            return store.path(sid)
        except KeyError:
            raise HTTPException(status_code=404, detail="session not found") from None

    # ------------------------------------------------------------------ auth
    @app.get("/api/me")
    async def me(request: Request):
        return {"auth_enabled": auth.enabled(), "authenticated": auth.verify_cookie(request.cookies.get(auth.COOKIE)),
                "version": __version__}

    @app.post("/api/login")
    async def login(body: LoginBody, request: Request):
        ip = request.client.host if request.client else "?"
        if limiter.blocked(ip):
            raise HTTPException(status_code=429, detail="too many attempts, try again later")
        if not auth.enabled():
            return {"ok": True}
        if not auth.check_token(body.token):
            limiter.fail(ip)
            raise HTTPException(status_code=401, detail="invalid token")
        limiter.reset(ip)
        resp = JSONResponse({"ok": True})
        secure = (request.url.scheme == "https" or os.environ.get("AKI_COOKIE_SECURE") == "1")
        resp.set_cookie(auth.COOKIE, auth.issue_cookie(), max_age=auth.max_age(), httponly=True,
                        samesite="strict", secure=secure, path="/")
        return resp

    @app.post("/api/logout")
    async def logout():
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(auth.COOKIE, path="/")
        return resp

    # ---------------------------------------------------------------- status
    def _status_sync() -> dict:
        out = {"pi": {"available": False}, "login": None, "model": None}
        try:
            v = subprocess.run(R.pi_base_command() + ["--version"], capture_output=True, text=True, timeout=60)
            out["pi"] = {"available": v.returncode == 0, "version": v.stdout.strip()}
        except Exception as e:  # noqa: BLE001
            out["pi"] = {"available": False, "error": str(e)}
            return out
        s = R.read_settings()
        model = os.environ.get("AKI_MODEL") or (f"{s['defaultProvider']}/{s['defaultModel']}"
                                                 if s.get("defaultProvider") and s.get("defaultModel") else None)
        provider = (model.split("/", 1)[0] if model else None) or s.get("defaultProvider") or R.DEFAULT_PROVIDER
        out["model"] = model
        try:
            c = subprocess.run(R.admin_command("auth", "check", "--provider", provider, "--json"),
                               capture_output=True, text=True, timeout=120)
            detail = json.loads(c.stdout) if c.stdout.strip().startswith("{") else {"raw": c.stdout.strip()[:200]}
            out["login"] = {"provider": provider, "ready": c.returncode == 0, "detail": detail}
        except Exception as e:  # noqa: BLE001
            out["login"] = {"provider": provider, "ready": False, "detail": str(e)}
        return out

    @app.get("/api/status", dependencies=[Depends(require_auth)])
    async def status():
        if time.time() - status_cache["at"] > 60 or status_cache["value"] is None:
            status_cache["value"] = await asyncio.get_running_loop().run_in_executor(None, _status_sync)
            status_cache["at"] = time.time()
        return status_cache["value"]

    # -------------------------------------------------------------- sessions
    @app.get("/api/sessions", dependencies=[Depends(require_auth)])
    async def list_sessions(request: Request):
        pi: PiManager = request.app.state.pi
        out = []
        for m in store.list():
            s = pi.sessions.get(m["id"])
            out.append({**m, "running": bool(s and s.alive), "busy": bool(s and s.busy)})
        return out

    @app.post("/api/sessions", dependencies=[Depends(require_auth)])
    async def create_session(body: SessionBody):
        return store.create(body.name)

    @app.delete("/api/sessions/{sid}", dependencies=[Depends(require_auth)])
    async def delete_session(sid: str, request: Request):
        session_dir(sid)
        await request.app.state.pi.stop(sid, forget=True)
        store.delete(sid)
        return {"ok": True}

    # ----------------------------------------------------------------- files
    @app.get("/api/sessions/{sid}/files", dependencies=[Depends(require_auth)])
    async def list_files(sid: str):
        session_dir(sid)
        ws = store.workspace(sid)
        return {sub: ws.list_files(sub) for sub in ("uploads", "outputs", "models")}

    @app.post("/api/sessions/{sid}/files", dependencies=[Depends(require_auth)])
    async def upload(sid: str, files: list[UploadFile] = File(...)):
        session_dir(sid)
        saved, errors = [], []
        for f in files[:50]:
            try:
                saved.append(await store.save_upload(sid, f))
            except UploadError as e:
                errors.append({"file": f.filename, "error": str(e)})
        store.touch(sid)
        return {"saved": saved, "errors": errors}

    @app.get("/api/sessions/{sid}/files/{path:path}", dependencies=[Depends(require_auth)])
    async def get_file(sid: str, path: str):
        session_dir(sid)
        try:
            p = store.workspace(sid).resolve(path)
        except WorkspaceError:
            raise HTTPException(status_code=404, detail="file not found") from None
        if any(part.startswith(".") for part in Path(path).parts):
            raise HTTPException(status_code=404, detail="file not found")
        ext = p.suffix.lower()
        if ext in INLINE_TYPES:
            return FileResponse(p, media_type=INLINE_TYPES[ext])
        return FileResponse(p, media_type="application/octet-stream", filename=p.name)

    @app.delete("/api/sessions/{sid}/files/{path:path}", dependencies=[Depends(require_auth)])
    async def delete_file(sid: str, path: str):
        session_dir(sid)
        if not path.replace("\\", "/").startswith("uploads/"):
            raise HTTPException(status_code=400, detail="only uploaded files can be deleted")
        try:
            p = store.workspace(sid).resolve(path)
        except WorkspaceError:
            raise HTTPException(status_code=404, detail="file not found") from None
        p.unlink()
        return {"ok": True}

    # ------------------------------------------------------------------ chat
    @app.post("/api/sessions/{sid}/messages", dependencies=[Depends(require_auth)])
    async def send_message(sid: str, body: MessageBody, request: Request):
        d = session_dir(sid)
        meta = store.meta(sid)
        uploads = [f["path"] for f in store.workspace(sid).list_files("uploads")]
        new = [u for u in uploads if u not in meta.get("announced_uploads", [])]
        message = with_upload_note(body.text, new)
        try:
            s = await request.app.state.pi.ensure_started(sid, d)
            resp = await s.prompt(body.text, message)
        except BusyError:
            raise HTTPException(status_code=409, detail="agent is still working on the previous request") from None
        except CapacityError as e:
            raise HTTPException(status_code=503, detail=str(e)) from None
        except Exception as e:  # noqa: BLE001
            log.exception("prompt failed")
            raise HTTPException(status_code=502, detail=f"agent error: {e}") from None
        updates = {"announced_uploads": uploads, "intro": True}  # a used session needs no introduction
        if meta.get("name", "").startswith("会话 ") and not meta.get("named"):
            updates.update(name=body.text.strip().splitlines()[0][:40] or meta["name"], named=True)
        store.touch(sid, **updates)
        return {"ok": bool(resp.get("success")), "disposition": (resp.get("data") or {}).get("disposition")}

    @app.post("/api/sessions/{sid}/intro", dependencies=[Depends(require_auth)])
    async def intro(sid: str, request: Request):
        """Let the agent introduce itself, once, in a session that has never been used (AKI_WEB_INTRO=0: off)."""
        d = session_dir(sid)
        if (os.environ.get("AKI_WEB_INTRO", "1").strip() == "0" or store.meta(sid).get("intro")
                or any((d / ".pi-sessions").glob("*.jsonl"))):
            return {"ok": True, "started": False}
        store.touch(sid, intro=True)  # no await since the check: a second tab cannot start another intro
        try:
            s = await request.app.state.pi.ensure_started(sid, d)
            resp = await s.prompt(None, INTRO_PROMPT)
        except BusyError:
            return {"ok": True, "started": False}
        except CapacityError as e:
            raise HTTPException(status_code=503, detail=str(e)) from None
        except Exception as e:  # noqa: BLE001
            log.exception("intro failed")
            raise HTTPException(status_code=502, detail=f"agent error: {e}") from None
        return {"ok": bool(resp.get("success")), "started": True}

    @app.post("/api/sessions/{sid}/abort", dependencies=[Depends(require_auth)])
    async def abort(sid: str, request: Request):
        session_dir(sid)
        s = request.app.state.pi.sessions.get(sid)
        if s and s.alive:
            await s.abort()
        return {"ok": True}

    @app.get("/api/sessions/{sid}/events", dependencies=[Depends(require_auth)])
    async def events(sid: str, request: Request, after: int = 0):
        d = session_dir(sid)
        s = request.app.state.pi.get(sid, d)
        # Ids are "<epoch>.<seq>". An id from another epoch (the server restarted since) cannot be resumed:
        # replay everything, after a "reset" that tells the page to clear what it shows.
        epoch, _, seq = (request.headers.get("last-event-id") or "").partition(".")
        if epoch == s.epoch and seq.isdigit():
            after = max(after, int(seq))
        q = s.subscribe()

        async def stream():
            try:
                if after == 0:
                    yield "event: reset\ndata: {}\n\n"
                yield f"event: state\ndata: {json.dumps({'busy': s.busy, 'running': s.alive})}\n\n"
                last = after
                for ev in s.replay(after):
                    last = ev["seq"]
                    yield f"id: {s.epoch}.{ev['seq']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if ev["seq"] <= last:
                        continue
                    last = ev["seq"]
                    yield f"id: {s.epoch}.{ev['seq']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            finally:
                s.unsubscribe(q)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ----------------------------------------------------------------- pages
    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    async def healthz():
        return Response("ok", media_type="text/plain")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
