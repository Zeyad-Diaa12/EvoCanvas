"""Draw the figures of the paper and print the numbers used in its tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from cuckoo_search import levy_steps
from experiments import METHODS, PHOTOS, RESULTS, load_photo, make_painter

FIGURES = Path("paper/figures")
COLORS = {"Random search": "#257de0", "Regular CS": "#f47230", "EvoCanvas": "#00b894"}
LINES = {"Random search": ":", "Regular CS": "--", "EvoCanvas": "-"}
COLUMN = 3.45
PAGE = 7.1

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#666666",
    "axes.grid": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def draw_walks():
    """A walk with normal steps next to a walk with Levy steps."""
    rng = np.random.default_rng(3)
    normal = rng.normal(size=(500, 2)).cumsum(axis=0)
    levy = np.array([levy_steps(rng, 2) for _ in range(500)]).cumsum(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.7))
    for ax, walk, title in zip(axes, (normal, levy), ("(a) Normal steps", "(b) Lévy steps")):
        ax.plot(*walk.T, color="#257de0", linewidth=0.7)
        ax.plot(*walk[0], "o", color="#191919", markersize=3)
        ax.set_title(title, fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=7)
    fig.tight_layout(w_pad=1)
    fig.savefig(FIGURES / "walks.pdf")


def draw_progress():
    """One painting at several rounds."""
    painter = make_painter("EvoCanvas", "coffee", seed=0)
    shown = [5, 20, 50, 100, 200]
    while not painter.is_finished:
        painter.step()

    fig, axes = plt.subplots(1, 6, figsize=(PAGE, 1.05))
    for ax, number in zip(axes, shown):
        ax.imshow(painter.canvas_at(number))
        ax.set_title(f"Round {number}", fontsize=8, pad=3)
        ax.set_xlabel(f"{painter.history[number].psnr:.1f} dB", labelpad=2)
    axes[-1].imshow(painter.target)
    axes[-1].set_title("Target", fontsize=8, pad=3)
    clear_axes(axes)
    fig.subplots_adjust(wspace=0.04)
    fig.savefig(FIGURES / "progress.pdf", dpi=300)


def draw_paintings():
    """The target and the result of every method, one photo per column."""
    photos = [load_photo(name) for name in PHOTOS]
    shapes = [photo.shape[1] / photo.shape[0] for photo in photos]
    runs = pd.read_csv(RESULTS / "runs.csv").query("seed == 0 and generations == 10")
    psnr = runs.set_index(["method", "photo"]).psnr

    fig, axes = plt.subplots(4, 5, figsize=(PAGE, 4.0), gridspec_kw={"width_ratios": shapes})
    for column, (name, photo) in enumerate(zip(PHOTOS, photos)):
        axes[0, column].imshow(photo)
        for row, method in enumerate(METHODS, start=1):
            axes[row, column].imshow(Image.open(RESULTS / f"{name}_{method.replace(' ', '_')}.png"))
            axes[row, column].set_xlabel(f"{psnr[method, name]:.1f} dB", labelpad=1, fontsize=7)
    for ax, label in zip(axes[:, 0], ["Target", *METHODS]):
        ax.set_ylabel(label)
    clear_axes(axes.flat)
    fig.subplots_adjust(wspace=0.03, hspace=0.2)
    fig.savefig(FIGURES / "paintings.pdf", dpi=300)


def clear_axes(axes):
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.spines[:].set_visible(False)


def draw_curves():
    """Quality against rounds, and quality against time."""
    curves = pd.read_csv(RESULTS / "curves.csv", index_col="round")
    runs = pd.read_csv(RESULTS / "runs.csv")
    by_time = runs.groupby(["method", "generations"])[["seconds", "psnr"]].mean()

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 3.9))
    for method in METHODS:
        style = dict(color=COLORS[method], linestyle=LINES[method], linewidth=1.5, label=method)
        top.plot(curves[method].loc[10:], **style)
        points = by_time.loc[method]
        bottom.plot(points.seconds, points.psnr, marker="o", markersize=4, **style)
    for generations, point in by_time.loc["EvoCanvas"].iterrows():
        bottom.annotate(f"T={generations}", (point.seconds, point.psnr), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=7, color="#666666")

    top.set(xlabel="Round", ylabel="PSNR (dB)", title="(a) Quality after each round")
    bottom.set(xlabel="Search time for 200 rounds (s)", ylabel="PSNR (dB)", title="(b) Quality against time")
    bottom.margins(y=0.15)
    top.legend(loc="lower right")
    for ax in (top, bottom):
        ax.title.set_fontsize(8)
    fig.tight_layout(h_pad=1)
    fig.savefig(FIGURES / "curves.pdf")


def print_tables():
    runs = pd.read_csv(RESULTS / "runs.csv")
    main_setup = runs[runs.generations == 10]
    print("\nMain comparison, mean over all photos and seeds")
    print(main_setup.groupby("method").mean(numeric_only=True).drop(columns=["seed", "generations"]).loc[METHODS].round(3).T)
    print("\nRuns that reached the random search quality")
    print(main_setup.groupby("method").goal_round.agg(["count", "size"]).loc[METHODS])
    print("\nPSNR for each photo, mean and standard deviation over the seeds")
    print(main_setup.groupby(["photo", "method"]).psnr.agg(["mean", "std"]).unstack(1).round(2).loc[PHOTOS].to_string())
    print("\nEffect of the number of generations")
    print(runs.groupby(["generations", "method"])[["psnr", "seconds", "evaluations"]].mean().unstack(1).round(2).to_string())


def draw_all():
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_walks()
    draw_progress()
    draw_paintings()
    draw_curves()
    print_tables()
