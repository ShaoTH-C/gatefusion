"""Render the two README figures from the paired trials and the gate runner."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"


def family(*names):
    for name in names:
        try:
            path = fonts.findfont(fonts.FontProperties(family=name), fallback_to_default=False)
        except ValueError:
            continue
        actual = fonts.FontProperties(fname=path).get_name()
        print(f"Rendering with {actual}")
        return actual
    raise RuntimeError(f"Install a font from {names}")


def export(fig, name):
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / name, facecolor="white", dpi=240, metadata={"Software": None})
    plt.close(fig)


def timing():
    data = np.genfromtxt(HERE / "timing.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    speeds = np.unique(data["speed_mps"])
    models = {
        "stamp": ("Image stamp", "black", "s", "-", "black"),
        "center": ("Center time", "#154e9b", "o", "--", "white"),
        "row": ("Row time", "#ba2925", "^", "-", "#ba2925"),
    }
    values = {}
    for key in models:
        groups = [data[(data["model"] == key) & (data["speed_mps"] == v)] for v in speeds]
        if not all(np.array_equal(np.sort(g["seed"]), np.arange(5)) for g in groups):
            raise ValueError("Expected five paired runs per model and speed")
        values[key] = np.array([g["pos_m"] for g in groups]) * 100

    serif = family("Times New Roman", "Liberation Serif", "DejaVu Serif")
    with mpl.rc_context({"font.family": serif, "font.size": 13, "axes.linewidth": 1, "axes.grid": False}):
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
        fig.subplots_adjust(left=0.080, right=0.982, bottom=0.176, top=0.964, wspace=0.26)
        for ax, panel, pair, limits, step in zip(
            axes, ("(a)", "(b)"), (("stamp", "center"), ("center", "row")), ((0, 18), (0.8, 2.6)), (3, 0.4)
        ):
            ax.set_xlim(2, 14)
            ax.set_xticks(speeds)
            ax.set_ylim(*limits)
            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2 if panel == "(b)" else 3))
            ax.tick_params(which="both", direction="in", top=True, right=True, width=0.95, length=5, pad=5)
            ax.tick_params(which="minor", length=2.7, width=0.75)
            ax.set_xlabel("Horizontal speed (m/s)", fontsize=15)
            ax.set_ylabel("Position RMSE (cm)", fontsize=15)
            ax.text(0.043, 0.954, panel, weight="bold", va="top", transform=ax.transAxes, fontsize=15)
            handles = []
            for key in pair:
                label, color, marker, line, fill = models[key]
                style = dict(
                    color=color,
                    marker=marker,
                    linestyle=line,
                    linewidth=1.45,
                    markerfacecolor=fill,
                    markeredgewidth=1.1,
                    markersize=5.6,
                )
                samples = values[key]
                ax.errorbar(speeds, samples.mean(1), samples.std(1, ddof=1), elinewidth=1, capsize=3.4, **style)
                handles.append(Line2D([], [], label=label, **style))
            ax.legend(
                handles=handles,
                frameon=False,
                loc="upper left",
                bbox_to_anchor=(0.15, 0.985),
                handlelength=2.3,
                handletextpad=0.55,
                labelspacing=0.3,
                fontsize=12.8,
            )
        export(fig, "timing.png")


def estimator():
    sans = family("Arial", "Liberation Sans", "DejaVu Sans")
    fig, ax = plt.subplots(figsize=(11.05, 5.59))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, 17.0), ylim=(0, 8.6), aspect="equal")
    ax.set_axis_off()
    ink, blue, data, choice = "#152330", "#144e78", "#e9f2f9", "#fff5de"
    edge = dict(edgecolor=ink, linewidth=1.08, joinstyle="miter")

    def text(x, y, s, size=13.0, color=ink):
        ax.text(x, y, s, fontsize=size, fontfamily=sans, color=color, linespacing=1.15, ha="center", va="center")

    def block(x, y, s, width=3.3, height=1.26):
        ax.add_patch(patches.Rectangle((x - width / 2, y - height / 2), width, height, facecolor="white", **edge))
        text(x, y, s)

    def stream(x, y, s):
        shape = [(x - 1.63, y - 0.63), (x + 1.27, y - 0.63), (x + 1.63, y + 0.63), (x - 1.27, y + 0.63)]
        ax.add_patch(patches.Polygon(shape, facecolor=data, **edge))
        text(x, y, s)

    def arrow(*xy, color=ink):
        pts = np.array(xy)
        ax.plot(*pts.T, linewidth=1.12, color=color, solid_capstyle="butt", solid_joinstyle="miter")
        d = pts[-1] - pts[-2]
        d = d / np.linalg.norm(d)
        p = pts[-1] - 0.19 * d
        w = 0.078 * np.array([-d[1], d[0]])
        ax.add_patch(patches.Polygon([pts[-1], p + w, p - w], color=color, lw=0))

    stream(1.84, 6.37, "IMU samples\nImage stamps")
    stream(1.84, 3.92, "Corner pixels\nVisibility mask")
    ax.add_patch(patches.Ellipse((1.84, 0.84), 2.62, 0.39, facecolor=data, **edge))
    ax.add_patch(patches.Rectangle((0.53, 0.84), 2.62, 1.04, facecolor=data, linewidth=0))
    for x in (0.53, 3.15):
        ax.plot([x, x], [0.84, 1.88], color=ink, lw=1.08)
    ax.add_patch(patches.Ellipse((1.84, 1.88), 2.62, 0.39, facecolor=data, **edge))
    text(1.84, 1.26, "3D gate map")

    block(5.92, 6.37, "Propagate to\nexposure center")
    block(5.92, 3.92, "Project at row times\nand match gates")
    arrow((3.29, 6.37), (4.27, 6.37))
    arrow((3.29, 3.92), (4.27, 3.92))
    arrow((3.15, 1.36), (5.92, 1.36), (5.92, 3.29))
    arrow((5.92, 5.74), (5.92, 4.55))

    diamond = [(8.32, 3.92), (10.05, 5.04), (11.78, 3.92), (10.05, 2.80)]
    ax.add_patch(patches.Polygon(diamond, facecolor=choice, **edge))
    text(10.05, 3.92, "Any gate\nmatched?")
    arrow((7.57, 3.92), (8.32, 3.92))
    block(14.03, 6.37, "Huber-weighted\nfilter update")
    arrow((10.05, 5.04), (10.05, 6.37), (12.38, 6.37))
    text(10.55, 5.61, "Yes", 12.5)
    arrow((11.78, 3.92), (14.03, 3.92))
    text(12.41, 4.23, "No", 12.5)
    arrow((14.03, 5.74), (14.03, 3.92))
    ax.add_patch(patches.Circle((14.03, 3.92), radius=0.072, color=ink, zorder=3))
    arrow((14.03, 3.92), (16.61, 3.92), (16.61, 8.18), (5.92, 8.18), (5.92, 7.0), color=blue)
    text(11.26, 7.79, "State and covariance for the next frame", 12.5, blue)

    arrow((14.03, 3.92), (14.03, 1.99))
    block(14.03, 1.36, "Record state and\nupdate diagnostics")
    stream(10.05, 1.36, "Track row")
    arrow((12.38, 1.36), (11.5, 1.36))
    export(fig, "estimator.png")


if __name__ == "__main__":
    mpl.rcdefaults()
    timing()
    estimator()
