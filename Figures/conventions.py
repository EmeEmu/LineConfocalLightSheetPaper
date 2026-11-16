import matplotlib.pyplot as plt
import numpy as np

plt.style.use("fig.mplstyle")

WIDTH_SINGLE_COLUMN = 89 / 25.4
WIDTH_DOUBLE_COLUMN = 183 / 25.4


def HEIGHT(h=170):
    if h > 170:
        raise TypeError()
    return h / 25.4


def panel_label(ax, label):
    return ax.text(
        -0.12,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="top",
        ha="left",
    )


DEPTH_COLORMAP = plt.cm.cool_r
LC_COLOR = "#0088FF"
LS_COLOR = "#FF8E05"
DELTA_COLOR = "k"
SW_COLORMAP = plt.cm.cool_r
