"""README figures. Each method keeps the same colour in every chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from skimage.measure import regionprops  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

from .benchmark import DENSITIES, METHOD_ORDER, _methods  # noqa: E402
from .metrics import object_metrics, positivity_index  # noqa: E402
from .segment import LABELS, ring_dab, stain_channels  # noqa: E402
from .synth import make_tile  # noqa: E402

COLORS = {"hed_watershed": "#257de0", "hed_otsu": "#f47230", "hed_adaptive": "#00b894", "gray_otsu": "#f2a600"}
POS, NEG = "#f47230", "#257de0"
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
DAB_CMAP = LinearSegmentedColormap.from_list("dab", ["#ffffff", "#c9925f", "#5a2d0c"])
HEM_CMAP = LinearSegmentedColormap.from_list("hem", ["#ffffff", "#7f86c6", "#1c1f5c"])

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": REF, "axes.labelcolor": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.titlelocation": "left", "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


def _outline(rgb: np.ndarray, labels: np.ndarray, color: str) -> np.ndarray:
    out = rgb.copy()
    out[find_boundaries(labels, mode="inner")] = _hex_rgb(color)
    return out


def _clean_axes(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def plot_method_comparison(summary: dict, path: Path) -> None:
    metrics = [("dice", "Pixel Dice"), ("f1", "Object F1 (IoU > 0.5)"), ("pq", "Panoptic Quality")]
    order = sorted(METHOD_ORDER, key=lambda m: summary["overall"][m]["pq"]["mean"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        for y, m in enumerate(order):
            s = summary["overall"][m][key]
            lo, hi = s["ci95"]
            ax.plot([lo, hi], [y, y], color=COLORS[m], linewidth=2.5, solid_capstyle="round")
            ax.plot(s["mean"], y, "o", color=COLORS[m], markersize=8, markeredgecolor="white", markeredgewidth=1.3)
            ax.annotate(f"{s['mean']:.3f}", (s["mean"], y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8.5, color=TEXT)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(order) - 0.3)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [LABELS[m] for m in order], color=TEXT)
    fig.suptitle(f"All {summary['n_test_tiles']} test tiles (mean, 95% bootstrap CI)", x=0.01, ha="left",
                 fontsize=10, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_density(summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for m in METHOD_ORDER:
        bd = summary["by_density"][m]
        xs = [int(k) for k in bd]
        for ax, key, scale in ((axes[0], "f1", 1), (axes[1], "count_error_rel", 100)):
            mean = np.array([bd[k][key]["mean"] for k in bd]) * scale
            lo = np.array([bd[k][key]["ci95"][0] for k in bd]) * scale
            hi = np.array([bd[k][key]["ci95"][1] for k in bd]) * scale
            lw = 2.6 if m == "hed_watershed" else 1.7
            ax.fill_between(xs, lo, hi, color=COLORS[m], alpha=0.12, linewidth=0)
            ax.plot(xs, mean, "-o", color=COLORS[m], linewidth=lw, markersize=5.5, markeredgecolor="white",
                    markeredgewidth=1, label=LABELS[m])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Object F1 (IoU > 0.5)")
    axes[0].set_title("Detection quality vs crowding")
    axes[1].axhline(0, color=REF, linestyle="--", linewidth=1)
    axes[1].set_ylabel("Count error (%)")
    axes[1].set_title("Under- / over-counting")
    for ax in axes:
        ax.set_xlabel("Nuclei per 256 × 256 tile")
        ax.set_xticks(DENSITIES)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.0), labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_examples(params: dict, path: Path, seed: int = 33_017, density: int = 70) -> None:
    """One crowded test tile: stain channels and each method's instances."""
    tile = make_tile(seed, n_nuclei=density)
    h, d = stain_channels(tile.image)
    methods = _methods(params)
    panels = [("Synthetic IHC tile", tile.image, None), ("Hematoxylin channel (deconvolved)", h, HEM_CMAP),
              ("DAB channel (deconvolved)", np.clip(d, 0, None), DAB_CMAP),
              (f"Ground truth: {len(np.unique(tile.instances)) - 1} nuclei", _outline(tile.image, tile.instances, "#191919"), None)]
    for m in ("gray_otsu", "hed_otsu", "hed_adaptive", "hed_watershed"):
        pred = methods[m](tile.image)
        o = object_metrics(tile.instances, pred)
        panels.append((f"{LABELS[m]}\n{o['n_pred']} found · F1 {o['f1']:.2f}", _outline(tile.image, pred, COLORS[m]), None))
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    for ax, (title, img, cmap) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap) if cmap else ax.imshow(img)
        ax.set_title(title, fontsize=9.5, loc="left", fontweight="normal", color=TEXT)
        _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_tuning(params: dict, path: Path) -> None:
    """Absolute floor under Otsu (two panels, one quantity each) and watershed marker spacing."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    od = params["min_od_sweep"]
    x = [r["min_od"] for r in od]
    chosen = params["min_od"]
    axes[0].plot(x, [r["pq"] for r in od], "-o", color=COLORS["hed_otsu"], linewidth=2.2, markersize=6,
                 markeredgecolor="white")
    axes[0].set_ylabel("Mean PQ (HED + Otsu)")
    axes[0].set_title("Floor under Otsu: average quality")
    axes[1].plot(x, [100 * r["worst_count_error_rel"] for r in od], "-o", color=COLORS["hed_otsu"],
                 linewidth=2.2, markersize=6, markeredgecolor="white")
    axes[1].set_ylabel("Worst tile's count error (%)")
    axes[1].set_title("Floor under Otsu: worst tile")
    for ax in axes[:2]:
        ax.axvline(chosen, color=REF, linestyle="--", linewidth=1)
        ax.set_xlabel("Absolute floor (hematoxylin OD)")

    sw = params["watershed_sweep"]
    md = [r["min_distance"] for r in sw]
    ax = axes[2]
    ax.plot(md, [r["pq"] for r in sw], "-o", color=COLORS["hed_watershed"], linewidth=2.4, markersize=6,
            markeredgecolor="white", label="Panoptic Quality")
    ax.plot(md, [r["f1"] for r in sw], "-o", color="#9dc8f7", linewidth=1.8, markersize=5,
            markeredgecolor="white", label="Object F1")
    ax.axvline(params["watershed_min_distance"], color=REF, linestyle="--", linewidth=1)
    ax.set_xticks(md)
    ax.set_xlabel("Watershed marker min_distance (px)")
    ax.set_ylabel("Score")
    ax.set_title("Watershed: over- vs under-splitting")
    ax.legend(fontsize=8.5, loc="center left", labelcolor=TEXT)
    fig.suptitle(f"Parameter tuning on {params['n_tuning_tiles']} separate tiles (dashed = chosen value)",
                 x=0.01, ha="left", fontsize=10, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_positivity(df: pd.DataFrame, summary: dict, path: Path) -> None:
    d = df[df.method == "hed_watershed"]
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 100], [0, 100], linestyle="--", color=REF, linewidth=1)
    ax.scatter(d.true_pi, d.pred_pi, s=22, color=COLORS["hed_watershed"], alpha=0.75, edgecolor="white", linewidth=0.6)
    err = summary["overall"]["hed_watershed"]["pi_abs_error_pp"]
    ax.annotate(f"mean |error| = {err['mean']:.1f} pp\n(95% CI {err['ci95'][0]:.1f}–{err['ci95'][1]:.1f})",
                (4, 86), color=TEXT, fontsize=9)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("True positivity index (%)")
    ax.set_ylabel("Measured positivity index (%)")
    ax.set_title("DAB positivity, per test tile")
    _save(fig, path)


def analyse_real(rgb: np.ndarray, params: dict) -> tuple[np.ndarray, dict, dict]:
    pred = _methods(params)["hed_watershed"](rgb)
    pos = {i: v > params["positivity_threshold"] for i, v in ring_dab(rgb, pred).items()}
    _, dab = stain_channels(rgb)
    areas = np.array([r.area for r in regionprops(pred)])
    stats = {"nuclei": int(len(pos)), "positive": int(sum(pos.values())),
             "positivity_index_pct": positivity_index(pos),
             "dab_area_fraction_pct": float(100 * (dab > params["positivity_threshold"]).mean()),
             "region_area_px_median": float(np.median(areas)) if len(areas) else 0.0,
             "region_area_px_p99": float(np.percentile(areas, 99)) if len(areas) else 0.0}
    return pred, pos, stats


def plot_real(rgb: np.ndarray, params: dict, path: Path) -> dict:
    pred, pos, stats = analyse_real(rgb, params)
    over = rgb.copy()
    pos_mask = np.isin(pred, [i for i, v in pos.items() if v])
    neg_mask = np.isin(pred, [i for i, v in pos.items() if not v])
    over[find_boundaries(np.where(pos_mask, pred, 0), mode="inner")] = _hex_rgb(POS)
    over[find_boundaries(np.where(neg_mask, pred, 0), mode="inner")] = _hex_rgb(NEG)
    h, _ = stain_channels(rgb)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, img, title, cmap in ((axes[0], rgb, "skimage.data.immunohistochemistry()", None),
                                 (axes[1], h, "Hematoxylin channel", HEM_CMAP),
                                 (axes[2], over, f"{stats['nuclei']} nuclei · {stats['positive']} DAB-positive (orange) · "
                                                 f"PI {stats['positivity_index_pct']:.1f}%", None)):
        ax.imshow(img, cmap=cmap) if cmap else ax.imshow(img)
        ax.set_title(title, fontsize=9.5, loc="left", fontweight="normal", color=TEXT)
        _clean_axes(ax)
    fig.suptitle("Real tissue (no annotations available: illustrative, not validated)", x=0.01, ha="left",
                 fontsize=10, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return stats
