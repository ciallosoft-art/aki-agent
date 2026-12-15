"""Shared-token authentication for the web UI (small-group deployment).

The token comes from AKI_WEB_TOKEN. Logging in sets an HMAC-signed, HttpOnly, SameSite=Strict
cookie (valid AKI_SESSION_DAYS days, default 7). Failed logins are rate-limited per client IP.
If AKI_WEB_TOKEN is empty, authentication is disabled — `aki serve` only allows that on localhost.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import defaultdict, deque

COOKIE = "aki_session"


def _token() -> str:
    return os.environ.get("AKI_WEB_TOKEN", "")


def enabled() -> bool:
    return bool(_token())


def _key() -> bytes:
    return hashlib.sha256(("aki-web-cookie-v1:" + _token()).encode("utf-8")).digest()


def check_token(candidate: str) -> bool:
    t = _token()
    return bool(t) and hmac.compare_digest(str(candidate or "").encode("utf-8"), t.encode("utf-8"))


def issue_cookie() -> str:
    issued = str(int(time.time()))
    nonce = secrets.token_hex(8)
    sig = hmac.new(_key(), f"{issued}.{nonce}".encode(), hashlib.sha256).hexdigest()
    return f"{issued}.{nonce}.{sig}"


def max_age() -> int:
    try:
        days = float(os.environ.get("AKI_SESSION_DAYS", "7"))
    except ValueError:
        days = 7
    return int(days * 86400)


def verify_cookie(value: str | None) -> bool:
    if not enabled():
        return True
    try:
        issued, nonce, sig = str(value or "").split(".")
        good = hmac.new(_key(), f"{issued}.{nonce}".encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, good) and 0 <= time.time() - int(issued) <= max_age()
    except (ValueError, TypeError):
        return False


class LoginRateLimiter:
    """At most `limit` failed attempts per IP within `window` seconds."""

    def __init__(self, limit: int = 5, window: float = 300.0):
        self.limit, self.window = limit, window
        self.failures: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def blocked(self, ip: str) -> bool:
        with self.lock:
            q = self.failures[ip]
            now = time.time()
            while q and now - q[0] > self.window:
                q.popleft()
            return len(q) >= self.limit

    def fail(self, ip: str) -> None:
        with self.lock:
            self.failures[ip].append(time.time())

    def reset(self, ip: str) -> None:
        with self.lock:
            self.failures.pop(ip, None)
