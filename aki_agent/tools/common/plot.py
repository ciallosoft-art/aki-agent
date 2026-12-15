"""Shared plotting helpers: Agg backend, figure saving, local plotting loader.

Every viz skill's ``plotting.py`` uses matplotlib headlessly. Centralising the
Agg setup and the save logic avoids 5x copy-paste, and keeping the
``sys.modules``-unique-name import pattern in one place prevents the module
collision that silently dropped viz routes when multiple skills loaded in the
same process.
"""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path

# Default output directory for generated figures (used by server defaults,
# HTTP route fallbacks, and CLI --out-dir).
DEFAULT_FIGURE_DIR = "output/figures"

# Configure the headless Agg backend BEFORE pyplot is imported anywhere.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use("Agg"))


def ensure_agg_backend() -> None:
    """Idempotent: make sure matplotlib uses the Agg (headless) backend."""
    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg")


def save_figure(fig, out_dir: str, name: str) -> str:
    """Save ``fig`` to ``<out_dir>/<name>.png`` and return the absolute path.

    Creates ``out_dir`` if needed and closes the figure afterwards.
    """
    out_dir = out_dir or DEFAULT_FIGURE_DIR
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"{name}.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return os.path.abspath(save_path)


# Okabe-Ito colorblind-safe categorical palette (publication friendly).
CB_PALETTE = [
    "#E69F00", "#56B4E9", "#009E73", "#F0E442",
    "#0072B2", "#D55E00", "#CC79A7", "#000000",
]


# CJK font fallback reserve: append matplotlib-recognised CJK fonts to the
# sans-serif list. This gives family-level fallback (and on some matplotlib
# builds, glyph-level fallback) so CJK text can render. NOTE: on the current
# build (matplotlib 3.10) the sans-serif list does NOT do per-glyph fallback,
# so the authoritative fix for "missing glyph" warnings on full-width
# punctuation is `sanitize_label` (NFKC) applied to labels before plotting.
_CJK_KEYWORDS = ("yahei", "simhei", "hei", "song", "noto", "cjk", "ming",
                 "wenquanyi", "fang", "kai")


def _cjk_fallback_fonts():
    """Return unique CJK font names matplotlib already knows about."""
    names = []
    for f in matplotlib.font_manager.fontManager.ttflist:
        low = f.name.lower()
        if any(k in low for k in _CJK_KEYWORDS) and f.name not in names:
            names.append(f.name)
    return names


_CJK_FONTS = _cjk_fallback_fonts()


def apply_publication_style() -> None:
    """Set a clean, journal-friendly matplotlib rcParams.

    - sans-serif stack (Arial -> Helvetica -> DejaVu Sans) with CJK fonts
      appended for glyph fallback (full-width punctuation / CJK labels)
    - 300 DPI figures, tight bounding box
    - thin axes, no chartjunk grid, frame-less legends
    - viridis default colormap (perceptually uniform, colorblind-safe)

    Safe to call multiple times; only sets parameters.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": (["Arial", "Helvetica", "DejaVu Sans"]
                            + _CJK_FONTS + ["sans-serif"]),
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 1.2,
        "axes.edgecolor": "#333333",
        "axes.grid": False,
        "axes.axisbelow": True,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "legend.fontsize": 9,
        "legend.frameon": False,
        "image.cmap": "viridis",
        "axes.unicode_minus": False,
    })


def sanitize_label(text: str) -> str:
    """Normalise full-width / compatibility characters in a label.

    e.g. "Centrifugation time \\uFF08min\\uFF09" -> "Centrifugation time (min)".
    NFKC collapses full-width punctuation and digits to their ASCII forms while
    leaving CJK ideographs intact, so axis/tick labels render without
    "missing glyph" warnings even when the active font (e.g. Arial) lacks those
    glyphs. Pass every user-supplied label (column names, tick labels) through
    this before handing it to matplotlib.
    """
    if not text:
        return text
    return unicodedata.normalize("NFKC", str(text))


def save_figures(fig, out_dir: str, name: str, formats=("png",)) -> dict:
    """Save ``fig`` to ``<out_dir>/<name>.<fmt>`` for every format in
    ``formats`` and return ``{fmt: absolute_path}``.

    Creates ``out_dir`` if needed and closes the figure afterwards. Use this
    when a caller wants vector output (pdf/svg) in addition to the raster PNG
    for publication. For the simple PNG-only case, prefer ``save_figure``.
    """
    out_dir = out_dir or DEFAULT_FIGURE_DIR
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for fmt in formats:
        save_path = os.path.join(out_dir, f"{name}.{fmt}")
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        paths[fmt] = os.path.abspath(save_path)
    plt.close(fig)
    return paths
