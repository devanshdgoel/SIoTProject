"""
_style.py

One look for every report figure, so that colour means the same thing on every
page. Imported by each figNN_*.py script; it owns no data and draws nothing.

Palette is Okabe-Ito, which survives greyscale printing and the common forms of
colour blindness. The roles are fixed by the figures brief:

    measured data        black       solid 0.9 pt
    model / learned      green       solid 1.3 pt
    persistence/default  grey        dashed
    sealed decay         blue        thin
    ventilated / window  orange      thin, orange band while a window is open
    rejected             light grey  thin
    error / wrong        vermillion  sparingly
    thresholds           dark grey   dotted, labelled at the right edge

Everything is plain ASCII on purpose: the report is set in a Word-family
document where an en dash or a curly quote pasted out of a figure turns into a
box. `axes.unicode_minus = False` makes matplotlib draw a hyphen for negatives
rather than U+2212.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt          # noqa: E402

HERE = Path(__file__).parent

# ---------------------------------------------------------------- colours
MEASURED = "#111111"
MODEL = "#009E73"
BASELINE = "#7F7F7F"
SEALED = "#0072B2"
VENTILATED = "#E69F00"
REJECTED = "#B0B0B0"
ERROR = "#D55E00"
THRESHOLD = "#555555"
GRID = "#e5e5e5"
COUPLED = "#CC79A7"

# Stage colours carried over from Fig. 3.1 so the two figures look related.
STAGE = {"collect": "#dbe9f7", "store": "#e6e6e6",
         "analyse": "#dff0d8", "output": "#fde8cf"}

# The system's own decision boundaries. Imported rather than retyped so a change
# in analysis_human.py cannot leave the figures quoting last week's numbers.
THRESHOLDS = (800.0, 1000.0, 1400.0)

# Page geometry, in inches, from the brief.
FULL_W = 6.8
HALF_W = 3.3
MAX_H = 3.4


def use():
    """Apply the house style. Call once at the top of every figure script."""
    plt.rcParams.update({
        # Liberation Sans is the metric clone of Arial; prefer whichever exists.
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        # A hyphen, not U+2212, so the glyph survives a paste into Word.
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.6,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
    })


def tidy(ax, ygrid=True, xgrid=False):
    """Horizontal gridlines only, behind the data."""
    ax.grid(axis="y", visible=bool(ygrid))
    ax.grid(axis="x", visible=bool(xgrid))
    ax.set_axisbelow(True)


def panel(ax, letter, dx=-0.085, dy=1.06):
    """The bold (a), (b), (c) at the top left of a panel."""
    ax.text(dx, dy, "(%s)" % letter, transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="top", ha="left")


def note(ax, text, xy, xytext, color=MEASURED, ha="left"):
    """A short callout: a thin leader line and at most a few words."""
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=6.5, color=color, ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=color,
                                shrinkA=0, shrinkB=2))


def thresholds(ax, which=THRESHOLDS, label=True, xmax=None):
    """Dotted threshold lines, labelled at the right edge where there is room."""
    for t in which:
        ax.axhline(t, color=THRESHOLD, lw=0.5, ls=":", zorder=1)
        if label:
            x = xmax if xmax is not None else ax.get_xlim()[1]
            ax.annotate("%d" % t, xy=(x, t), xycoords="data", fontsize=6,
                        color=THRESHOLD, va="center", ha="left",
                        xytext=(2, 0), textcoords="offset points",
                        annotation_clip=False)


def n_label(ax, text, loc="upper right"):
    """The sample size, stated in the panel rather than only in the caption."""
    x, y, ha, va = (0.98, 0.96, "right", "top")
    if loc == "upper left":
        x, ha = 0.02, "left"
    if loc == "lower right":
        y, va = 0.04, "bottom"
    if loc == "lower left":
        x, ha, y, va = 0.02, "left", 0.04, "bottom"
    ax.text(x, y, text, transform=ax.transAxes, fontsize=6.5,
            ha=ha, va=va, color="#333333")


def save(fig, stem, rows=None, header=None):
    """Write the PNG, the SVG and the exact plotted data as CSV.

    The CSV is not a courtesy. A figure whose numbers cannot be re-read is a
    picture, and the brief asks for every plotted value to be checkable.
    """
    HERE.mkdir(parents=True, exist_ok=True)
    png, svg = HERE / ("%s.png" % stem), HERE / ("%s.svg" % stem)
    fig.savefig(png, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.02)
    out = [str(png.name), str(svg.name)]
    if rows is not None:
        csv_path = HERE / ("%s_data.csv" % stem)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if header:
                w.writerow(header)
            w.writerows(rows)
        out.append(csv_path.name)
    plt.close(fig)
    print("  wrote " + ", ".join(out))
    return png
