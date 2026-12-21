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
from .ki67 import DETECTOR_LABELS  # noqa: E402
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


# ----------------------------------------------------------------------------- real data (NuInsSeg)
def plot_real_overall(real: dict, synthetic_pq: float, path: Path) -> None:
    """Dumbbell: PQ with synthetic-tuned vs real-tuned parameters, per method, on unseen organs."""
    ov = real["overall"]
    order = sorted(METHOD_ORDER, key=lambda m: ov["real_tuned"][m]["pq"]["mean"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for y, m in enumerate(order):
        a = ov["synthetic_tuned"][m]["pq"]["mean"]
        b = ov["real_tuned"][m]["pq"]["mean"]
        lo, hi = ov["real_tuned"][m]["pq"]["ci95"]
        ax.plot([a, b], [y, y], color=REF, linewidth=1.5, zorder=1)
        ax.plot(a, y, "o", markersize=8, markerfacecolor="white", markeredgecolor=COLORS[m], markeredgewidth=1.8, zorder=2)
        ax.plot([lo, hi], [y, y], color=COLORS[m], linewidth=2.5, solid_capstyle="round", zorder=2)
        ax.plot(b, y, "o", markersize=9, color=COLORS[m], markeredgecolor="white", markeredgewidth=1.3, zorder=3)
        ax.annotate(f"{a:.2f}", (a, y), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.5,
                    color=TEXT_2)
        ax.annotate(f"{b:.2f}", (b, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
    ax.axvline(synthetic_pq, color=REF, linestyle="--", linewidth=1)
    ax.annotate(f"best PQ on synthetic tiles ({synthetic_pq:.2f})", (synthetic_pq, -0.75), xytext=(-5, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8.5, color=TEXT_2)
    ax.set_yticks(range(len(order)), [LABELS[m] for m in order], color=TEXT)
    ax.set_ylim(-1.1, len(order) - 0.4)
    ax.set_xlim(0, max(0.75, synthetic_pq + 0.05))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Panoptic Quality on unseen organs\nhollow: tuned on synthetic tiles · filled: re-tuned on real tissue (95% CI)")
    ax.set_title(f"Real H&E tissue: NuInsSeg, {real['n_test_images']} test images from {len(real['test_organs'])} organs")
    _save(fig, path)


def plot_real_by_organ(real: dict, path: Path) -> None:
    org = real["by_organ"]
    names = sorted(org, key=lambda o: org[o]["pq"])
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(names) + 1.4))
    y = np.arange(len(names))
    ax.barh(y, [org[o]["pq"] for o in names], height=0.62, color=COLORS["hed_watershed"])
    mean = real["overall"]["real_tuned"]["hed_watershed"]["pq"]["mean"]
    ax.axvline(mean, color=REF, linestyle="--", linewidth=1)
    ax.annotate(f"mean {mean:.2f}", (mean, len(names) - 0.4), xytext=(4, 0), textcoords="offset points",
                fontsize=8.5, color=TEXT_2, va="center")
    ax.set_yticks(y, [f"{o} (n={org[o]['n_images']})" for o in names], color=TEXT, fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Panoptic Quality, HED + Otsu + watershed (re-tuned)")
    ax.set_title("Per-organ quality on the test organs")
    _save(fig, path)


def plot_real_examples(real: dict, records: pd.DataFrame, data_items: list, path: Path) -> None:
    """Best, median and worst test image for the re-tuned watershed."""
    from .real import load, segmenters
    d = records[(records.setting == "real_tuned") & (records.method == "hed_watershed") & (records.n_gt >= 15)]
    d = d.sort_values("pq")
    picks = [d.iloc[-1], d.iloc[len(d) // 2], d.iloc[0]]
    lookup = {(it["organ"], it["name"]): it for it in data_items}
    seg = segmenters(real["params"]["real_tuned"])["hed_watershed"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.2))
    for col, (row, tag) in enumerate(zip(picks, ("best", "median", "worst"))):
        rgb, gt, vague = load(lookup[(row.organ, row.image)])
        pred = seg(rgb)
        axes[0, col].imshow(_outline(rgb, gt, "#191919"))
        axes[0, col].set_title(f"{tag}: {row.organ}\nexpert outlines ({int(row.n_gt)} nuclei)", fontsize=9.5,
                               loc="left", fontweight="normal", color=TEXT)
        axes[1, col].imshow(_outline(rgb, pred, COLORS["hed_watershed"]))
        axes[1, col].set_title(f"pipeline: {int(row.n_pred)} found · F1 {row.f1:.2f} · PQ {row.pq:.2f}", fontsize=9.5,
                               loc="left", fontweight="normal", color=TEXT)
    for ax in axes.ravel():
        _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", pil_kwargs={"quality": 88})  # photo content: JPEG keeps it small
    plt.close(fig)


# ----------------------------------------------------------------------------- Ki-67 (BCData)
KI67_AS_BUILT = ("synthetic_tuned", "h_watershed", "ring")  # the synthetic benchmark's pipeline, unchanged
KI67_ADAPTED = ("real_tuned", "hd_adaptive", "nuclear")     # best detector on the tuning images, nuclear DAB


def _ki67_row(summary: dict, setting: str, det: str, feat: str) -> dict:
    return next(r for r in summary["overall"]
                if r["setting"] == setting and r["detector"] == det and r["feature"] == feat)


def plot_ki67_summary(summary: dict, path: Path) -> None:
    """Left: detection F1 per detector. Right: Ki-67 index error for the 2 x 2 design choices."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.1, 1]})
    dets = ["gray_otsu", "h_otsu", "h_adaptive", "h_watershed", "hd_otsu", "hd_adaptive", "hd_watershed"]
    col = {"gray_otsu": COLORS["gray_otsu"], "otsu": COLORS["hed_otsu"], "adaptive": COLORS["hed_adaptive"],
           "watershed": COLORS["hed_watershed"]}
    for y, det in enumerate(dets[::-1]):
        c = col[det] if det == "gray_otsu" else col[det.split("_")[1]]
        re = _ki67_row(summary, "real_tuned", det, "nuclear")["f1"]
        a.plot(re["ci95"], [y, y], color=c, linewidth=2.5, solid_capstyle="round")
        a.plot(re["mean"], y, "o", markersize=9, color=c, markeredgecolor="white", markeredgewidth=1.3, zorder=3)
        a.annotate(f"{re['mean']:.2f}", (re["mean"], y), xytext=(0, 8), textcoords="offset points", ha="center",
                   fontsize=8.5, color=TEXT)
        syn = [r for r in summary["overall"] if r["setting"] == "synthetic_tuned" and r["detector"] == det]
        if syn:
            s = syn[0]["f1"]["mean"]
            a.plot([s, re["mean"]], [y, y], color=REF, linewidth=1.2, zorder=1)
            a.plot(s, y, "o", markersize=8, markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.8, zorder=2)
            a.annotate(f"{s:.2f}", (s, y), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.5,
                       color=TEXT_2)
    a.set_yticks(range(len(dets)), [DETECTOR_LABELS[d] for d in dets[::-1]], color=TEXT)
    a.set_xlim(0, 1)
    a.set_ylim(-0.8, len(dets) - 0.4)
    a.grid(axis="y", visible=False)
    a.set_xlabel("Cell detection F1\nhollow: synthetic-tuned · filled: re-tuned (95% CI)")
    a.set_title("Finding the tumour cells")

    combos = [("synthetic_tuned", "h_watershed", "ring", "As built (H + watershed, ring)"),
              ("real_tuned", "h_adaptive", "ring", "Re-tuned: H, ring DAB"),
              ("real_tuned", "h_adaptive", "nuclear", "Re-tuned: H, nuclear DAB"),
              ("real_tuned", "hd_adaptive", "ring", "Re-tuned: H+DAB, ring DAB"),
              ("real_tuned", "hd_adaptive", "nuclear", "Re-tuned: H+DAB, nuclear DAB")]
    for y, (s, det, feat, name) in enumerate(combos[::-1]):
        r = _ki67_row(summary, s, det, feat)["pi_abs_error"]
        b.barh(y, r["mean"], height=0.62, color=COLORS["hed_adaptive"] if s == "real_tuned" else REF)
        b.plot(r["ci95"], [y, y], color=TEXT_2, linewidth=1.2)
        b.annotate(f"{r['mean']:.1f}", (r["ci95"][1], y), xytext=(5, 0), textcoords="offset points", va="center",
                   fontsize=8.5, color=TEXT)
    b.set_yticks(range(len(combos)), [c[3] for c in combos[::-1]], color=TEXT)
    b.grid(axis="y", visible=False)
    b.set_xlabel("Mean |index error| per image (percentage points)")
    b.set_xlim(0, 75)
    b.set_title("Ki-67 index error (adaptive threshold)")
    _save(fig, path)


def plot_ki67_scatter(records: pd.DataFrame, summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, (setting, det, feat), name in zip(axes, (KI67_AS_BUILT, KI67_ADAPTED),
                                              ("As built for synthetic tiles\n(H + Otsu + watershed, ring DAB)",
                                               "Re-tuned for Ki-67\n(H+DAB, fixed threshold, nuclear DAB)")):
        d = records[(records.setting == setting) & (records.detector == det) & (records.feature == feat)]
        r = _ki67_row(summary, setting, det, feat)
        ax.plot([0, 100], [0, 100], color=REF, linestyle="--", linewidth=1)
        ax.scatter(d.pi_gt, d.pi_pred, s=14, color=COLORS["hed_watershed"], alpha=0.55, edgecolors="none")
        ax.set_title(f"{name}\nMAE {r['pi_abs_error']['mean']:.1f} pp · bias {r['pi_bias']['mean']:+.1f} pp · "
                     f"r = {r['pi_pearson_r']:.2f}", fontsize=10)
        ax.set_xlim(0, 100); ax.set_ylim(0, 101); ax.set_aspect("equal")
        ax.set_xlabel("Expert Ki-67 index (%)")
    axes[0].set_ylabel("Pipeline Ki-67 index (%)")
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_ki67_features(cells: pd.DataFrame, summary: dict, path: Path, detector: str = "hd_adaptive") -> None:
    d = cells[cells.detector == detector]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, feat, name in zip(axes, ("ring", "nuclear"), ("DAB in a ring around the nucleus", "DAB inside the nucleus")):
        hi = np.quantile(d[feat], 0.995)
        bins = np.linspace(min(0, d[feat].min()), hi, 60)
        ax.hist(d[feat][~d.positive], bins=bins, color=NEG, alpha=0.55, density=True, label="expert: negative")
        ax.hist(d[feat][d.positive], bins=bins, color=POS, alpha=0.55, density=True, label="expert: positive")
        ax.set_title(f"{name}  (AUC {summary['feature_auc'][detector][feat]:.2f})", fontsize=10.5)
        ax.set_xlabel("Mean DAB optical density")
        ax.set_yticks([])
    axes[0].legend(loc="upper right", fontsize=9)
    _save(fig, path)


def plot_ki67_examples(records: pd.DataFrame, summary: dict, items: list, path: Path) -> None:
    from .ki67 import centroids, cell_features, detect, load
    _, det, feat = KI67_ADAPTED
    p = summary["params"]["real_tuned"][det]
    d = records[(records.setting == "real_tuned") & (records.detector == det) & (records.feature == feat)]
    d = d.sort_values("pi_gt")
    picks = [d.iloc[int(q * (len(d) - 1))] for q in (0.15, 0.5, 0.9)]
    lookup = {it["name"]: it for it in items}
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
    for col, row in enumerate(picks):
        rgb, pos, neg = load(lookup[str(row.image)])
        small, lab = detect(rgb, det, p)
        cents = centroids(lab, rgb.shape)
        is_pos = cell_features(small, lab)[feat] > p["thresholds"][feat]
        for ax, pts_pos, pts_neg, title in (
                (axes[0, col], pos, neg, f"expert: {len(pos)} positive, {len(neg)} negative · index {row.pi_gt:.0f}%"),
                (axes[1, col], cents[is_pos], cents[~is_pos],
                 f"pipeline: {int(is_pos.sum())} positive, {int((~is_pos).sum())} negative · index {row.pi_pred:.0f}%")):
            ax.imshow(rgb)
            ax.scatter(pts_neg[:, 1], pts_neg[:, 0], s=22, facecolors="none", edgecolors=NEG, linewidths=1.4)
            ax.scatter(pts_pos[:, 1], pts_pos[:, 0], s=22, facecolors="none", edgecolors=POS, linewidths=1.4)
            ax.set_title(title, fontsize=9.5, loc="left", fontweight="normal", color=TEXT)
            _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", pil_kwargs={"quality": 88})
    plt.close(fig)
