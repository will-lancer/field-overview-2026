"""House style for every paper figure: soft pastel blues and navy ink, serif type from
the growth video (Baskerville; Baskerville italic for panel titles), no titles that repeat the caption, hairline grids.
Area colours (src/field_overview/areas.py) and Figs 1-2 keep their colours; this module changes everything else.
Usage:  import figstyle; figstyle.apply()   then use figstyle.BLUE, figstyle.INK, ... instead of hard-coded colours."""
import pathlib

import matplotlib
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parents[2]
FONTS = ROOT / "local/fonts"

# Palette: --ice #bde3f5, --ink #0a2540, --ink-soft (ink at 68%), --hair (ink at 14%), --contact #2f74a8
INK = "#0a2540"        # text, emphasis
INK2 = "#586b7d"       # axis labels, tick labels, secondary text (ink at 68% on white)
HAIR = "#dde0e4"       # axis lines (ink at 14% on white)
GRID = "#eef0f2"       # gridlines (ink at 7% on white)
ICE = "#bde3f5"        # lightest fill
BLUE = "#a9cbea"       # the default single-series fill (pastel)
MID = "#78a9d6"        # second series / emphasis on pastel
DEEP = "#2f74a8"       # strong accent (lines that must read over fills)
FADE = "#c9d2db"       # de-emphasised / "other" / greyed-out marks
SEQ = ["#f3f9fd", "#dcedf8", ICE, "#9fcde9", MID, "#4f8cc0", DEEP, "#1d4f7a", INK]  # light -> dark, one hue
PAIR = [BLUE, DEEP]    # two non-identity series (e.g. arXiv vs forums when not using source colours)

# Soft replacement for the old saturated PAL (same slots: 0 arXiv, 1 Alignment Forum, 2 LessWrong, 3 blogs/podcasts/AN,
# 4-7 misc). Slots 0-3 pass the CVD and normal-vision separation checks (dataviz validator, all pairs); no orange.
# Used everywhere except Figs 1-2 (K2 fig2, M1), which keep the original colours (user, 2026-12-04).
PAL = ["#9cc3e8", "#3f5f8a", "#b07ca0", "#e9cf92", "#e3a9b8", "#8cbfa3", "#b9a7dd", "#d9a08f"]
PAL_ORIG = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_SOFT = dict(zip(PAL_ORIG, PAL))


def soft(hexcol):
    """The soft version of an old PAL colour (unchanged if it is not one)."""
    return _SOFT.get(hexcol.lower(), hexcol)


def lighten(hexcol, f=0.35):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


def darken(hexcol, f=0.25):
    """Mix toward the navy ink: for small marks (map points, thin lines) where a pastel would vanish on white."""
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    ir, ig, ib = (int(INK[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (round(r + (ir - r) * f), round(g + (ig - g) * f), round(b + (ib - b) * f))


BG_PTS = "#e9edf1"  # background points on highlight maps (lighter than FADE so pastel highlights stay visible)


def pastel_areas(col, f=0.35):
    """Area colours (areas.COL / AREA_COL) lightened toward white: same hue per area, softer. Not for Figs 1-2."""
    return {k: lighten(v, f) for k, v in col.items()}


def text_on(hexcol):
    """Ink or white, whichever reads better on a fill."""
    r, g, b = (int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else "white"


def font_file():
    """Path of a serif font file, for tools that need a file instead of a font name (the word cloud):
    Baskerville if it is in local/fonts/, otherwise the serif font that comes with matplotlib."""
    f = FONTS / "Baskerville.ttf"
    return str(f) if f.exists() else font_manager.findfont("DejaVu Serif")


def _register_fonts():
    for f in FONTS.glob("Baskerville*.ttf"):
        font_manager.fontManager.addfont(str(f))


def apply(base_size=9):
    _register_fonts()
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Baskerville", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "custom", "mathtext.rm": "Baskerville", "mathtext.it": "Baskerville:italic",
        "font.size": base_size, "axes.titlesize": base_size, "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 1, "ytick.labelsize": base_size - 1, "legend.fontsize": base_size - 1,
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 6,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": HAIR, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "xtick.major.pad": 4, "ytick.major.pad": 4,
        "legend.frameon": False, "legend.handlelength": 1.2, "legend.handleheight": 0.9,
        "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "patch.linewidth": 0,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def panel_title(ax, text, **kw):
    """Small italic panel label for small multiples / multi-panel figures (the only titles we keep)."""
    if "fontsize" not in kw:  # a bit larger than the axes text so titles stay legible once scaled into the paper
        kw["fontsize"] = 1.35 * matplotlib.font_manager.FontProperties(size=matplotlib.rcParams["axes.titlesize"]).get_size_in_points()
    ax.set_title(text, fontstyle="italic", color=INK, loc="left", **kw)
