"""Tune on one set of synthetic tiles, test on another, stress-test against nucleus density."""

from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import bootstrap_ci, dice_iou, match_instances, object_metrics, positivity_index
from .segment import LABELS, hed_adaptive, hed_otsu, hed_watershed, gray_otsu, ring_dab
from .synth import make_tile

DENSITIES = [10, 25, 45, 70, 100]  # nuclei per 256 x 256 tile
# seeds 20_000+ were the first test set; a failure found there turned them into a development set,
# so every reported number comes from a fresh, never-inspected test set (30_000+)
TUNE_SEED, DEV_SEED, TEST_SEED = 10_000, 20_000, 30_000
METHOD_ORDER = ["hed_watershed", "hed_otsu", "hed_adaptive", "gray_otsu"]
ADAPTIVE_GRID = {"block": [31, 51, 81], "floor": [0.6, 0.8, 1.0]}
WATERSHED_GRID = [2, 3, 4, 5, 6, 8]
MIN_OD_GRID = [0.0, 0.010, 0.014, 0.018, 0.022, 0.026, 0.030, 0.034]


def _tuning_tiles(n: int) -> list:
    """Log-uniform density from 8 to 100 nuclei, so sparse tiles are well represented."""
    rng = np.random.default_rng(TUNE_SEED)
    return [make_tile(TUNE_SEED + i, n_nuclei=int(round(np.exp(rng.uniform(np.log(8), np.log(100))))))
            for i in range(n)]


def tune(tiles: list) -> dict:
    """Pick free parameters by mean Panoptic Quality on the tuning tiles; also record the full sweeps."""
    sweep_od = []
    for od in MIN_OD_GRID:  # absolute floor under Otsu, shared by all hematoxylin-based methods
        res = [object_metrics(t.instances, hed_otsu(t.image, min_od=od)) for t in tiles]
        sweep_od.append({"min_od": od, "pq": float(np.mean([r["pq"] for r in res])),
                         "worst_count_error_rel": float(np.max([r["count_error_rel"] for r in res]))})
    # the floor guards against a rare failure, so take the highest one that costs (almost) nothing
    best_pq = max(r["pq"] for r in sweep_od)
    min_od = max(r["min_od"] for r in sweep_od if r["pq"] >= best_pq - 0.002)

    sweep_ad = []
    for block, floor in product(ADAPTIVE_GRID["block"], ADAPTIVE_GRID["floor"]):
        pq = np.mean([object_metrics(t.instances, hed_adaptive(t.image, block, floor, min_od))["pq"] for t in tiles])
        sweep_ad.append({"block": block, "floor": floor, "pq": float(pq)})
    best_ad = max(sweep_ad, key=lambda r: r["pq"])

    sweep_ws = []
    for md in WATERSHED_GRID:
        res = [object_metrics(t.instances, hed_watershed(t.image, min_distance=md, min_od=min_od)) for t in tiles]
        sweep_ws.append({"min_distance": md, "pq": float(np.mean([r["pq"] for r in res])),
                         "f1": float(np.mean([r["f1"] for r in res])),
                         "count_error_rel": float(np.mean([r["count_error_rel"] for r in res]))})
    best_md = max(sweep_ws, key=lambda r: r["pq"])["min_distance"]

    # DAB ring threshold: maximise accuracy on nuclei the tuned watershed found (labels from ground truth)
    ring_vals, truth = [], []
    for t in tiles:
        pred = hed_watershed(t.image, min_distance=best_md, min_od=min_od)
        dab = ring_dab(t.image, pred)
        for g, p, _ in match_instances(t.instances, pred):
            ring_vals.append(dab[p])
            truth.append(t.positive[g])
    ring_vals, truth = np.array(ring_vals), np.array(truth)
    cands = np.quantile(ring_vals, np.linspace(0.02, 0.98, 97))
    acc = [((ring_vals > c) == truth).mean() for c in cands]
    pos_thr = float(cands[int(np.argmax(acc))])

    return {"min_od": float(min_od), "min_od_sweep": sweep_od,
            "adaptive": {"block": best_ad["block"], "floor": best_ad["floor"]}, "adaptive_sweep": sweep_ad,
            "watershed_min_distance": int(best_md), "watershed_sweep": sweep_ws,
            "positivity_threshold": pos_thr, "positivity_tuning_accuracy": float(max(acc)),
            "n_tuning_tiles": len(tiles)}


def _methods(params: dict) -> dict:
    ad, md, od = params["adaptive"], params["watershed_min_distance"], params["min_od"]
    return {"hed_watershed": lambda im: hed_watershed(im, min_distance=md, min_od=od),
            "hed_otsu": lambda im: hed_otsu(im, min_od=od),
            "hed_adaptive": lambda im: hed_adaptive(im, ad["block"], ad["floor"], od),
            "gray_otsu": gray_otsu}


def evaluate(params: dict, per_density: int) -> pd.DataFrame:
    methods = _methods(params)
    thr = params["positivity_threshold"]
    rows = []
    for d_i, density in enumerate(DENSITIES):
        for k in range(per_density):
            seed = TEST_SEED + d_i * 1000 + k
            t = make_tile(seed, n_nuclei=density)
            true_pi = positivity_index(t.positive)
            gt_ring = ring_dab(t.image, t.instances)  # classifier alone, on perfect masks
            pi_on_gt = positivity_index({i: v > thr for i, v in gt_ring.items()})
            for name, fn in methods.items():
                t0 = time.perf_counter()
                pred = fn(t.image)
                dt = time.perf_counter() - t0
                obj = object_metrics(t.instances, pred)
                dice, iou = dice_iou(t.instances, pred)
                pi = positivity_index({i: v > thr for i, v in ring_dab(t.image, pred).items()})
                rows.append({"density": density, "seed": seed, "method": name, "dice": dice, "iou": iou, **obj,
                             "true_pi": true_pi, "pred_pi": pi, "pi_abs_error_pp": abs(pi - true_pi),
                             "pi_abs_error_pp_on_gt_masks": abs(pi_on_gt - true_pi), "time_ms": 1000 * dt})
    return pd.DataFrame(rows)


METRICS = ["dice", "iou", "precision", "recall", "f1", "sq", "pq", "count_error_rel", "pi_abs_error_pp", "time_ms"]


def summarize(df: pd.DataFrame, params: dict) -> dict:
    out = {"tuned_params": params, "densities": DENSITIES, "n_test_tiles": int(df.seed.nunique()),
           "overall": {}, "by_density": {}}
    for m in METHOD_ORDER:
        d = df[df.method == m]
        out["overall"][m] = {"label": LABELS[m]}
        for k in METRICS:
            out["overall"][m][k] = {"mean": float(d[k].mean()), "ci95": bootstrap_ci(d[k])}
        out["by_density"][m] = {
            str(dens): {k: {"mean": float(g[k].mean()), "ci95": bootstrap_ci(g[k])}
                        for k in ("dice", "f1", "pq", "count_error_rel", "pi_abs_error_pp")}
            for dens, g in d.groupby("density")}
    gt = df[df.method == METHOD_ORDER[0]]
    out["positivity_classifier_on_gt_masks_pi_error_pp"] = {"mean": float(gt.pi_abs_error_pp_on_gt_masks.mean()),
                                                            "ci95": bootstrap_ci(gt.pi_abs_error_pp_on_gt_masks)}
    return out


def save(df: pd.DataFrame, summary: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.round(5).to_csv(out / "records.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
