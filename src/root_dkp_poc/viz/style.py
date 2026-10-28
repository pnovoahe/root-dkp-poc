"""Publication plotting defaults (Helvetica/Arial, Okabe–Ito), adapted from example/."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

FIG_DPI = 300
FONT_SIZE = 10

_HELV_CANDIDATES = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    # Linux: Nimbus Sans is the URW Helvetica clone (metrically identical)
    "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_HELV_BOLD_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _helvetica_path(*, weight: str = "normal") -> str | None:
    candidates = _HELV_BOLD_CANDIDATES if weight == "bold" else _HELV_CANDIDATES
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def helvetica(size: float | None = None, *, weight: str = "normal") -> FontProperties:
    """FontProperties bound to a real Helvetica/Arial file (not mathtext)."""
    path = _helvetica_path(weight=weight)
    kw: dict = {"weight": weight}
    if size is not None:
        kw["size"] = size
    if path is not None:
        return FontProperties(fname=path, **kw)
    return FontProperties(family="Helvetica", **kw)


OKABE_ITO = (
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    "#000000",
)

METHOD_ORDER = ("exact", "oracle", "myopic", "sma", "seasonal", "holt")
METHOD_LABELS = {
    "exact": "EXACT",
    "oracle": "ORACLE",
    "myopic": "TMO",
    "sma": "SMA",
    "seasonal": "SEASONAL",
    "holt": "HW",
}
METHOD_COLORS = {
    "exact": OKABE_ITO[7],
    "oracle": OKABE_ITO[4],
    "myopic": OKABE_ITO[5],
    "sma": OKABE_ITO[0],
    "seasonal": OKABE_ITO[2],
    "holt": OKABE_ITO[1],
}


def apply_paper_style(font_size: int | None = None) -> None:
    if font_size is None:
        font_size = FONT_SIZE
    path = _helvetica_path()
    sans = ["Helvetica", "Arial", "DejaVu Sans"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": sans,
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size + 1,
            "legend.fontsize": font_size - 1,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.format": "pdf",
            "savefig.bbox": "tight",
            "savefig.dpi": FIG_DPI,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Helvetica",
            "mathtext.it": "Helvetica:italic",
            "mathtext.bf": "Helvetica:bold",
            "mathtext.sf": "Helvetica",
        }
    )
    if path is not None:
        from matplotlib import font_manager

        font_manager.fontManager.addfont(path)
        plt.rcParams["font.sans-serif"] = [
            font_manager.FontProperties(fname=path).get_name(),
            "Helvetica",
            "Arial",
            "DejaVu Sans",
        ]


def style_square_box(ax: Axes, *, square: bool = True) -> None:
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("black")
        spine.set_linewidth(1.0)
    if square:
        ax.set_box_aspect(1)


def save_figure(fig: Figure, path_stem: Path) -> list[Path]:
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in (".pdf", ".png"):
        out = path_stem.with_suffix(ext)
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        written.append(out)
    plt.close(fig)
    return written
