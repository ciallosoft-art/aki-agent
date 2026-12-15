"""Shared HTTP/MCP parameter-parsing helpers.

Imported by ``servers/*/server.py`` to convert the raw string parameters that
arrive via the HTTP query string / JSON body (and, for completeness, MCP
string args) into typed Python values.

Centralising these here (a) removes the per-server duplication of ``parse_bool``
and (b) replaces the cryptic ``ValueError: invalid literal for int() with base
10: 'abc'`` that bare ``int(p.get(...))`` casts produce with an actionable
message naming the offending parameter.
"""

from __future__ import annotations


def parse_bool(v, default: bool = True) -> bool:
    """Parse an HTTP/MCP bool param (string or bool) into a Python bool."""
    if isinstance(v, bool):
        return v
    if v is None or v == "":
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "y", "t")


def parse_int(v, default: int = 0, name: str = "value") -> int:
    """Parse an int param, raising a readable error on bad input.

    ``name`` is used in the error message so the caller knows which parameter
    was malformed (e.g. ``"perplexity must be an integer, got 'abc'"``).
    """
    if v is None or v == "":
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer, got {v!r}")


def parse_float(v, default: float = 0.0, name: str = "value") -> float:
    """Parse a float param, raising a readable error on bad input.

    See :func:`parse_int` for the ``name`` convention.
    """
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {v!r}")
