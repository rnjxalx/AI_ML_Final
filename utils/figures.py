"""Recreate the report figures from computed counts, without a display server."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from utils.paths import CLASSES

INK = "#162c43"
MUTED = "#50697a"
VAL = "#3e62b3"
TEST = "#00786e"
BG = "#f0f4f7"


def accuracy_plot(path, metrics):
    fig, ax = plt.subplots(figsize=(9.6, 4.35))
    fig.subplots_adjust(left=.242, bottom=.13, top=.73, right=.82)
    fig.text(.04, .878, "Dance classification accuracy", color=INK, weight="bold", fontsize=19)
    fig.text(.04, .798, "15 classes    /    D5 MLP    /    seed 42    /    epoch 30",
             color=MUTED, fontsize=10)
    for key, name, color, x in (("val", "Validation", VAL, .696), ("test", "Test", TEST, .862)):
        fig.text(x, .89, "●  " + name, color=color, fontsize=11, weight="bold")
    groups = ["raw_windows", "windows", "videos"]
    for i, key in enumerate(groups):
        for split, dy, color in (("val", .17, VAL), ("test", -.17, TEST)):
            m = metrics[split][key]
            y = 2-i+dy
            pct = 100*m["accuracy"]
            ax.barh(y, 100, .26, color=BG)
            ax.barh(y, pct, .26, color=color)
            ax.text(pct-1.7, y, f"{pct:.2f}%", color="white", ha="right",
                    va="center", fontsize=10, weight="bold")
            ax.text(102, y, f"{m['correct']} / {m['total']}", va="center", color=INK, fontsize=10)
    ax.set_yticks([2, 1, 0], ["Raw windows", "Smoothed windows", "Whole videos"],
                  fontsize=11, color=INK)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], color=MUTED)
    ax.set_xlim(0, 100)
    ax.tick_params(length=0, pad=10)
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def confusion(path, counts, title):
    fig, ax = plt.subplots(figsize=(7.35, 7.7))
    fig.subplots_adjust(left=.127, right=.962, top=.845, bottom=.105)
    correct, total = counts.trace(), counts.sum()
    fig.text(.057, .927, title, fontsize=18, color=INK, weight="bold")
    fig.text(.057, .88, f"{correct} of {total} correct   /   {correct/total:.2%} accuracy"
             "   /   Counts by class", fontsize=11, color=MUTED)
    palette = LinearSegmentedColormap.from_list("counts", [BG, "#67b9b2", "#00554f"])
    peak = counts.max()
    ax.imshow(counts, vmin=0, vmax=peak, cmap=palette)
    for i, j in zip(*np.nonzero(counts)):
        value = counts[i, j]
        color = "white" if value/peak > .57 else INK
        if i != j:
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, facecolor="#ffdfca"))
            color = "#993507"
        ax.text(j, i, str(value), color=color, ha="center", va="center", weight="bold", fontsize=11)
    ticks = np.arange(len(CLASSES))
    ax.set_xticks(ticks, CLASSES)
    ax.set_yticks(ticks, CLASSES)
    ax.set_xticks(np.arange(-.5, len(ticks)), minor=True)
    ax.set_yticks(np.arange(-.5, len(ticks)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="both", length=0, colors=INK, labelsize=9, pad=6)
    ax.set_xlabel("Predicted class", labelpad=10, color=INK)
    ax.set_ylabel("True class", labelpad=8, color=INK)
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_results(folder, metrics, matrices):
    accuracy_plot(folder / "accuracy.png", metrics)
    confusion(folder / "confusion_matrix.png", matrices["test"][1], "Test   /   Whole videos")
    confusion(folder / "test_windows.png", matrices["test"][0], "Test   /   Smoothed windows")
    confusion(folder / "val_windows.png", matrices["val"][0], "Validation   /   Smoothed windows")
