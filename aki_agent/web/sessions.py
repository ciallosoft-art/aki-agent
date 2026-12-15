"""Web sessions: one isolated workspace directory per chat session, plus safe uploads."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from ..tools.workspace import Workspace, sanitize_name

SESSION_ID_RE = re.compile(r"^[a-f0-9]{32}$")
ALLOWED_UPLOAD_EXTS = (".csv", ".tsv", ".csv.gz", ".xlsx", ".xls", ".txt", ".md", ".json")
MB = 1024 * 1024
META = ".meta.json"  # hidden: never listed to the LLM nor served by the file API


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class UploadError(ValueError):
    pass


class SessionStore:
    def __init__(self, data_dir: str | os.PathLike):
        self.root = Path(data_dir).resolve() / "sessions"
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_file_bytes = _env_int("AKI_MAX_UPLOAD_MB", 50) * MB
        self.max_session_bytes = _env_int("AKI_MAX_SESSION_MB", 500) * MB

    # ------------------------------------------------------------------ sessions
    def path(self, sid: str) -> Path:
        if not SESSION_ID_RE.match(sid or ""):
            raise KeyError(sid)
        p = self.root / sid
        if not (p / META).is_file():
            raise KeyError(sid)
        return p

    def create(self, name: str = "") -> dict:
        sid = uuid.uuid4().hex
        p = self.root / sid
        Workspace(p)
        now = time.time()
        meta = {"id": sid, "name": (name or "").strip()[:80] or time.strftime("会话 %m-%d %H:%M"),
                "created_at": now, "updated_at": now}
        (p / META).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return meta

    def meta(self, sid: str) -> dict:
        return json.loads((self.path(sid) / META).read_text(encoding="utf-8"))

    def touch(self, sid: str, **updates) -> dict:
        meta = self.meta(sid)
        meta.update(updates)
        meta["updated_at"] = time.time()
        (self.path(sid) / META).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return meta

    def list(self) -> list[dict]:
        out = []
        for p in self.root.iterdir():
            if SESSION_ID_RE.match(p.name) and (p / META).is_file():
                try:
                    out.append(json.loads((p / META).read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue
        return sorted(out, key=lambda m: m.get("updated_at", 0), reverse=True)

    def delete(self, sid: str) -> None:
        shutil.rmtree(self.path(sid), ignore_errors=True)

    def workspace(self, sid: str) -> Workspace:
        return Workspace(self.path(sid))

    # ------------------------------------------------------------------- uploads
    @staticmethod
    def safe_filename(filename: str) -> str:
        base = Path(str(filename or "").replace("\\", "/")).name
        low = base.lower()
        ext = next((e for e in sorted(ALLOWED_UPLOAD_EXTS, key=len, reverse=True) if low.endswith(e)), None)
        if not ext:
            raise UploadError(f"不支持的文件类型：{base}（允许：{', '.join(ALLOWED_UPLOAD_EXTS)}）")
        stem = sanitize_name(base[: len(base) - len(ext)], "data")
        return stem + ext

    def session_bytes(self, sid: str) -> int:
        return sum(f.stat().st_size for f in self.path(sid).rglob("*") if f.is_file())

    def unique_upload_path(self, sid: str, filename: str) -> Path:
        up = self.path(sid) / "uploads"
        up.mkdir(exist_ok=True)
        name = self.safe_filename(filename)
        low = name.lower()
        ext = next(e for e in sorted(ALLOWED_UPLOAD_EXTS, key=len, reverse=True) if low.endswith(e))
        stem = name[: len(name) - len(ext)]
        cand, i = up / name, 1
        while cand.exists():
            cand = up / f"{stem}_{i}{ext}"
            i += 1
        return cand

    async def save_upload(self, sid: str, upload) -> dict:
        """Stream an UploadFile to uploads/ enforcing per-file and per-session limits."""
        dest = self.unique_upload_path(sid, upload.filename)
        budget = self.max_session_bytes - self.session_bytes(sid)
        written = 0
        tmp = dest.with_name(dest.name + ".part")
        try:
            with open(tmp, "wb") as f:
                while chunk := await upload.read(1 << 20):
                    written += len(chunk)
                    if written > self.max_file_bytes:
                        raise UploadError(f"{upload.filename} 超过单文件上限 {self.max_file_bytes // MB} MB")
                    if written > budget:
                        raise UploadError(f"会话存储超过上限 {self.max_session_bytes // MB} MB")
                    f.write(chunk)
            if written == 0:
                raise UploadError(f"{upload.filename} 是空文件")
            os.replace(tmp, dest)
        finally:
            if tmp.exists():
                tmp.unlink()
        return {"path": f"uploads/{dest.name}", "size_bytes": written, "original_name": upload.filename}
