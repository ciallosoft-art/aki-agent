"""Workspace sandbox: every path a tool touches must stay inside one directory.

Layout of a workspace (one per web session, or the current directory in the CLI):

    uploads/   datasets provided by the user (web uploads land here)
    outputs/   figures / tables written by tools (outputs/<tool>/<name>.<ext>)
    models/    models trained by the server itself (trusted; see modeling.py)

Rules enforced here:
* tool inputs are paths RELATIVE to the workspace root; absolute paths, drive letters,
  ``..`` components and symlinks that resolve outside the root are rejected;
* tool outputs always go to ``outputs/<tool>/`` with a sanitised file stem;
* paths returned to the model are workspace-relative (no server paths leak).
"""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path, PurePosixPath, PureWindowsPath

SUBDIRS = ("uploads", "outputs", "models")
HIDDEN_PREFIXES = (".",)
_NAME_RE = re.compile(r"[^\w\-.]+", re.UNICODE)


class WorkspaceError(ValueError):
    """Raised for any path that is invalid or escapes the workspace."""


def sanitize_name(name: str, default: str = "result", max_len: int = 80) -> str:
    """File-name stem: keep letters/digits (incl. CJK), '-', '_', '.'; no separators."""
    name = unicodedata.normalize("NFKC", str(name or "")).strip()
    name = name.replace("/", "_").replace("\\", "_")
    name = _NAME_RE.sub("_", name).strip("._")
    return (name or default)[:max_len]


class Workspace:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for d in SUBDIRS:
            (self.root / d).mkdir(exist_ok=True)

    # ------------------------------------------------------------------ inputs
    def resolve(self, rel: str, *, must_exist: bool = True, kind: str = "file") -> Path:
        """Resolve a workspace-relative path safely.

        ``kind`` is "file", "dir" or "any". Raises WorkspaceError on any violation.
        """
        if rel is None or str(rel).strip() == "":
            raise WorkspaceError("path is empty")
        raw = str(rel).strip().replace("\\", "/")
        if raw.startswith("/") or PureWindowsPath(raw).drive or PureWindowsPath(raw).is_absolute():
            raise WorkspaceError(f"absolute paths are not allowed: {rel!r}; use a path relative to the workspace, "
                                 f"e.g. 'uploads/data.csv'")
        parts = PurePosixPath(raw).parts
        if any(p == ".." for p in parts):
            raise WorkspaceError(f"'..' is not allowed in paths: {rel!r}")
        candidate = (self.root / Path(*parts)).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise WorkspaceError(f"path escapes the workspace: {rel!r}")
        if must_exist and not candidate.exists():
            raise WorkspaceError(f"not found in workspace: {rel!r}. Call list_files to see available files.")
        if must_exist and kind == "file" and not candidate.is_file():
            raise WorkspaceError(f"not a file: {rel!r}")
        if must_exist and kind == "dir" and not candidate.is_dir():
            raise WorkspaceError(f"not a directory: {rel!r}")
        return candidate

    # ----------------------------------------------------------------- outputs
    def output_dir(self, tool: str) -> Path:
        d = self.root / "outputs" / sanitize_name(tool, "tool")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def models_dir(self) -> Path:
        d = self.root / "models"
        d.mkdir(exist_ok=True)
        return d

    def rel(self, path: str | os.PathLike) -> str:
        """Workspace-relative POSIX path for a path inside the workspace."""
        p = Path(path).resolve()
        try:
            return p.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def relativize(self, obj):
        """Recursively turn absolute in-workspace path strings into relative ones."""
        if isinstance(obj, dict):
            return {k: self.relativize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.relativize(v) for v in obj]
        if isinstance(obj, str) and len(obj) < 1024:
            try:
                p = Path(obj)
                if p.is_absolute():
                    rp = p.resolve()
                    if rp == self.root or self.root in rp.parents:
                        return rp.relative_to(self.root).as_posix()
            except (OSError, ValueError):
                pass
        return obj

    # ------------------------------------------------------------------ listing
    def list_files(self, subdir: str = "", max_entries: int = 500) -> list[dict]:
        base = self.resolve(subdir, kind="dir") if subdir else self.root
        out = []
        for p in sorted(base.rglob("*")):
            rel_parts = p.relative_to(self.root).parts
            if any(part.startswith(HIDDEN_PREFIXES) for part in rel_parts):
                continue
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp != self.root and self.root not in rp.parents:
                continue  # symlink pointing outside: never list
            out.append({"path": p.relative_to(self.root).as_posix(), "size_bytes": p.stat().st_size})
            if len(out) >= max_entries:
                break
        return out
