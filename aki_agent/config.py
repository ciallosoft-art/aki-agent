"""Tolerant numeric settings from environment variables.

A malformed value (e.g. "4   # comment" from an EnvironmentFile line with a trailing comment)
must not crash the server: it is logged and the default is used.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("aki.config")


def _num(name: str, default, cast):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw.strip())
    except ValueError:
        log.warning("ignoring invalid %s=%r (expected a number); using default %r", name, raw, default)
        return default


def env_int(name: str, default: int) -> int:
    return _num(name, default, int)


def env_float(name: str, default: float) -> float:
    return _num(name, default, float)
