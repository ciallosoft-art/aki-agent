"""Shared data-IO helpers for skill servers.

Centralises the per-server duplication of table loaders (see :func:`read_table`),
the ``separate_y=false`` target split, and the numeric-column guard so every
viz skill behaves identically.
"""

from __future__ import annotations

import os
import re
import json


import pandas as pd


_ONE_GB = 1024 ** 3


def read_table(path: str, columns: list[str] | None = None,
               sheet_name: int | str = 0, **kwargs) -> pd.DataFrame:
    """Load a tabular file into a DataFrame, dispatching on the file extension.

    One entry point for every skill that ingests a raw table, so format
    handling lives in a single place:

      * ``.csv``              -> pandas.read_csv
      * ``.csv.gz``           -> pandas.read_csv (gzip-compressed CSV)
      * ``.xlsx`` / ``.xls``  -> pandas.read_excel (sheet_name selects the sheet)

    The match is case-insensitive on the full extension, so ``DATA.CSV.GZ``
    resolves to the gzip reader just like ``data.csv.gz``. For Excel files,
    ``sheet_name`` controls which worksheet is returned (``0`` = first sheet,
    a sheet-name string, or an explicit integer index); it is popped out of
    ``kwargs`` so it never collides with pandas' own reader arguments.

    ``columns`` selects a subset of columns (forwarded as pandas ``usecols``).
    Pass it to avoid materialising unneeded columns — and it is *required* for
    files larger than 1 GB: a full-table load of a huge file is rejected (see
    the large-file guard below), so for large inputs you must read a subset via
    ``columns`` or via ``nrows`` (a header / preview peek, e.g. ``nrows=0`` or
    ``nrows=5``).

    Any remaining ``kwargs`` are forwarded verbatim to the underlying pandas
    reader, letting callers pass ``sep``, ``encoding``, ``header``, ``engine``,
    etc.

    Large-file guard: if the file exceeds 1 GB and neither ``columns`` nor
    ``nrows`` is supplied, the function raises ``ValueError`` instead of
    loading the whole table into memory. This keeps big-file workflows (e.g.
    streaming type profiling / preview, which read only a header or a few
    sample rows) safe, while still allowing a bounded column or row subset.

    Raises a readable ``ValueError`` for an unsupported extension, or for a
    > 1 GB file read without ``columns`` / ``nrows``.
    """
    p = str(path)
    low = p.lower()
    sheet_name = kwargs.pop("sheet_name", sheet_name)

    # Never materialise a whole > 1 GB table in memory.
    if columns is None and kwargs.get("nrows") is None:
        size = os.path.getsize(p)
        if size > _ONE_GB:
            raise ValueError(
                f"refusing to read the whole table: {os.path.basename(p)} is "
                f"{size / _ONE_GB:.2f} GB (> 1 GB). Read a subset instead — pass "
                f"`columns` to select specific columns, or `nrows` for a header "
                f"/ preview peek (e.g. nrows=0). Full-table loads of huge files "
                f"are not allowed."
            )

    if columns is not None:
        kwargs["usecols"] = columns

    if low.endswith(".csv.gz"):
        return pd.read_csv(p, compression="gzip", **kwargs)
    if low.endswith(".csv"):
        return pd.read_csv(p, **kwargs)
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(p, sheet_name=sheet_name, **kwargs)
    raise ValueError(
        f"unsupported table format: {path!r} "
        f"(supported extensions: .csv, .csv.gz, .xlsx, .xls)"
    )


def load_json(path: str):
    """Load a JSON file (e.g. knowledge_entries.json) and return its parsed content.

    Used by the vector-knowledge-base controller to read per-schema entry files.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_doi(doi_or_uid: str) -> str:
    """Normalise a DOI or paper uid to the on-disk folder slug.

    The parsed-paper folder name uses dashes (``-``), while a raw DOI uses
    slashes (``/``). This helper accepts either form (plus a ``https://doi.org/…``
    or ``doi:`` prefix) and returns the dash-form slug, suitable for joining with
    a papers base dir to form ``<papers_dir>/<slug>/paper.md``.

    Examples:
        ``10.1002/adhm.201901448``                 -> ``10.1002-adhm.201901448``
        ``10.1002-adhm.201901448``                 -> ``10.1002-adhm.201901448``
        ``https://doi.org/10.1002/adhm.201901448`` -> ``10.1002-adhm.201901448``
        ``doi:10.1002/adhm.201901448``             -> ``10.1002-adhm.201901448``
    """
    s = (doi_or_uid or "").strip()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    if s.lower().startswith("doi:"):
        s = s[4:]
    s = s.strip().strip("/")
    return s.replace("/", "-")


def save_json(data, path: str) -> None:
    """Write ``data`` as UTF-8 JSON (indent=2, ensure_ascii=False) to ``path``.

    Creates the parent directory if missing. Symmetric with :func:`load_json`.
    """
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_target_series(path: str, col: int = 0) -> pd.Series:
    """Load a single column of a table as the y target Series.

    ``col`` is the zero-based column index to read (default ``0`` = first
    column). Only that column is read (via ``read_table(columns=[col])``), so
    the call is subset-safe even on > 1 GB files. ``.csv``, ``.csv.gz`` and
    ``.xlsx`` / ``.xls`` inputs are all accepted.
    """
    return read_table(path, columns=[col]).iloc[:, 0]




def resolve_y(combined_path: str, y_col: str):
    """Split a combined CSV into ``(X, y)`` by extracting ``y_col``.

    Used when ``separate_y=false``: the target column lives in the same CSV
    as the features. Returns ``(X_without_y_col, y_series)``.

    Raises a readable ``ValueError`` if ``y_col`` is missing or not present
    in the table.
    """
    if not y_col:
        raise ValueError("y_col is required when separate_y=false")
    df = read_table(combined_path)
    if y_col not in df.columns:
        raise ValueError(
            f"y_col '{y_col}' not found in {combined_path}; "
            f"available columns: {sorted(df.columns)}"
        )
    y = df[y_col]
    X = df.drop(columns=[y_col])
    return X, y


def require_numeric_columns(df: pd.DataFrame, ctx: str = "input") -> None:
    """Raise a readable error if ``df`` contains non-numeric columns.

    Viz skills (mutual information, correlation, model inference) need numeric
    data; a stray TEXT column would otherwise crash deep inside the plotting
    library with an opaque message. No automatic type conversion is performed
    (by design — the caller selects/pre-encodes the right columns).
    """
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f"{ctx} must contain only NUMERIC columns, but these are non-numeric: "
            f"{non_numeric}. Select only numeric feature columns (or pre-encode "
            f"categoricals) before calling this tool."
        )
