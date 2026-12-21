"""Ki-67 validation on BCData (point annotations of positive and negative tumour cells).

Ki-67 is a nuclear antigen. A positive cell has a brown (DAB) nucleus and a negative
cell a blue (hematoxylin) nucleus. The synthetic benchmark models a membrane marker
instead: DAB in a ring around a blue nucleus. This module measures what that mismatch
costs on real Ki-67 slides and what fixes it. Two choices are varied:

- detection channel: hematoxylin only ("h") or hematoxylin + DAB ("hd")
- positivity feature: DAB in a ring around the nucleus ("ring") or inside it ("nuclear")

BCData gives one point per annotated tumour cell, not an outline, so predictions are
reduced to centroids and matched to the expert points within a fixed radius.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata
from skimage import io
from skimage.filters import gaussian, threshold_local
from skimage.measure import label

from .metrics import bootstrap_ci
from .segment import _clean, downscale, gray_otsu, nuclear_threshold, ring_dab, split_touching, stain_channels

DETECTORS = ["gray_otsu", "h_otsu", "h_adaptive", "h_watershed", "hd_otsu", "hd_adaptive", "hd_watershed"]
DETECTOR_LABELS = {"gray_otsu": "Grayscale + Otsu", "h_otsu": "H + Otsu", "h_adaptive": "H + adaptive",
                   "h_watershed": "H + watershed", "hd_otsu": "H+DAB + Otsu", "hd_adaptive": "H+DAB + adaptive",
                   "hd_watershed": "H+DAB + watershed"}
FEATURES = ["ring", "nuclear"]

RADIUS_PX = 15        # px at 0.2239 µm/px (3.4 µm): under half the median spacing of neighbouring expert points (32 px)
SCALES = [1.5, 2.0, 2.5, 3.0]
# threshold = max(factor x Otsu, min_od). factor 0 turns Otsu off and leaves a fixed optical-density
# threshold: on Ki-67 slides the darkest brown nuclei form Otsu's upper mode, so Otsu's cut can land far
# above the pale blue negative nuclei.
FACTORS = [0.0, 0.25, 0.5, 0.75, 1.0]
MIN_ODS = [0.02, 0.03, 0.04, 0.05, 0.07, 0.1]
MIN_DISTANCES = [3, 4, 5, 6, 8]
N_TUNE = 200          # training images used for tuning (seeded sample)
SEED = 7


# ----------------------------------------------------------------------------- data
def find_root(path: Path) -> Path:
    """Accept the extracted folder or its parent (zips often add one extra level)."""
    for cand in (path, path / "BCData"):
        if (cand / "images").is_dir() and (cand / "annotations").is_dir():
            return cand
    raise FileNotFoundError(f"no BCData images/ and annotations/ folders under {path}")


def list_images(root: Path, split: str) -> list[dict]:
    root = find_root(root)
    items = []
    for p in sorted((root / "images" / split).glob("*.png"), key=lambda p: (len(p.stem), p.stem)):
        ann = root / "annotations" / split
        items.append({"split": split, "name": p.stem, "image": str(p),
                      "positive": str(ann / "positive" / f"{p.stem}.h5"),
                      "negative": str(ann / "negative" / f"{p.stem}.h5")})
    return items


def read_points(path: str) -> np.ndarray:
    """Expert points as (row, col). The .h5 files store them as (x, y)."""
    if not os.path.exists(path):
        return np.empty((0, 2))
    with h5py.File(path, "r") as f:
        xy = np.asarray(f["coordinates"], float).reshape(-1, 2)
    return xy[:, ::-1].copy()


def load(item: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = io.imread(item["image"])[..., :3]
    return rgb, read_points(item["positive"]), read_points(item["negative"])


# ----------------------------------------------------------------------------- detection
def od_channel(rgb: np.ndarray, channel: str) -> np.ndarray:
    """Smoothed optical density of the stain(s) that mark nuclei."""
    h, d = stain_channels(rgb)
    raw = h if channel == "h" else h + np.clip(d, 0, None)
    return gaussian(raw, 1)


def segment_channel(c: np.ndarray, kind: str, p: dict) -> np.ndarray:
    """The three synthetic-benchmark methods, applied to any optical-density channel."""
    thr = nuclear_threshold(c, p["min_od"], p["factor"])
    if kind == "otsu":
        return label(_clean(c > thr))
    if kind == "adaptive":
        return label(_clean((c > threshold_local(c, p["block"], offset=0)) & (c > p["floor"] * thr)))
    return split_touching(_clean(c > thr), p["min_distance"])


def detect(rgb: np.ndarray, detector: str, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Segment a rescaled copy. Returns that copy and its labels (features are measured there)."""
    small = downscale(rgb, p["scale"])
    if detector == "gray_otsu":
        return small, gray_otsu(small)
    channel, kind = detector.split("_")
    return small, segment_channel(od_channel(small, channel), kind, p)


def centroids(labels: np.ndarray, full_shape: tuple) -> np.ndarray:
    """Instance centroids in full-resolution (row, col) coordinates."""
    n = int(labels.max())
    if n == 0:
        return np.empty((0, 2))
    c = np.asarray(ndi.center_of_mass(np.ones(labels.shape), labels, np.arange(1, n + 1)), float).reshape(-1, 2)
    sy, sx = full_shape[0] / labels.shape[0], full_shape[1] / labels.shape[1]
    return (c + 0.5) * [sy, sx] - 0.5


def cell_features(small: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    n = int(labels.max())
    if n == 0:
        return {"ring": np.empty(0), "nuclear": np.empty(0)}
    idx = np.arange(1, n + 1)
    _, dab = stain_channels(small)
    ring = ring_dab(small, labels)
    return {"ring": np.array([ring.get(i, 0.0) for i in idx]),
            "nuclear": np.asarray(ndi.mean(dab, labels, idx), float)}


# ----------------------------------------------------------------------------- scoring
def match(gt: np.ndarray, pred: np.ndarray, radius: float = RADIUS_PX) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matching (Hungarian) of points closer than `radius`."""
    if len(gt) == 0 or len(pred) == 0:
        return np.empty(0, int), np.empty(0, int)
    d = cdist(gt, pred)
    r, c = linear_sum_assignment(np.where(d <= radius, d, 1e9))
    ok = d[r, c] <= radius
    return r[ok], c[ok]


def _f1(tp: int, n_gt: int, n_pred: int) -> float:
    return 2 * tp / (n_gt + n_pred) if n_gt + n_pred else 1.0


def score_image(pos: np.ndarray, neg: np.ndarray, cents: np.ndarray, is_pos: np.ndarray) -> dict:
    gt = np.vstack([pos, neg])
    gt_pos = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    r, c = match(gt, cents)
    tp = len(r)
    tp_pos = len(match(pos, cents[is_pos])[0])
    tp_neg = len(match(neg, cents[~is_pos])[0])
    pi_gt = 100 * len(pos) / len(gt) if len(gt) else np.nan
    pi_pred = 100 * is_pos.mean() if len(cents) else 0.0
    return {"n_gt": len(gt), "n_gt_pos": len(pos), "n_pred": len(cents), "n_pred_pos": int(is_pos.sum()), "tp": tp,
            "precision": tp / len(cents) if len(cents) else 0.0, "recall": tp / len(gt) if len(gt) else 1.0,
            "f1": _f1(tp, len(gt), len(cents)),
            "f1_pos": _f1(tp_pos, len(pos), int(is_pos.sum())), "f1_neg": _f1(tp_neg, len(neg), int((~is_pos).sum())),
            "class_acc": float(np.mean(is_pos[c] == gt_pos[r])) if tp else np.nan,
            "pi_gt": pi_gt, "pi_pred": pi_pred, "pi_error": pi_pred - pi_gt}


def auc(values: np.ndarray, positive: np.ndarray) -> float:
    """ROC AUC via the rank-sum identity: P(a positive cell scores above a negative one)."""
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if not n1 or not n0:
        return float("nan")
    ranks = rankdata(values)
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_threshold(values: np.ndarray, positive: np.ndarray) -> float:
    """Threshold with the highest balanced accuracy (mean of sensitivity and specificity)."""
    cands = np.unique(np.quantile(values, np.linspace(0.01, 0.99, 197)))
    best, best_ba = float(cands[0]), -1.0
    for t in cands:
        pred = values > t
        ba = 0.5 * (pred[positive].mean() + (~pred[~positive]).mean())
        if ba > best_ba:
            best, best_ba = float(t), ba
    return best


# ----------------------------------------------------------------------------- tuning
def _tune_one(args) -> list[dict]:
    """Detection F1 for every grid point on one training image (worker process)."""
    item, adaptive = args
    rgb, pos, neg = load(item)
    gt = np.vstack([pos, neg])

    def f1_of(lab):
        cents = centroids(lab, rgb.shape)
        return _f1(len(match(gt, cents)[0]), len(gt), len(cents))

    rows = []
    for scale in SCALES:
        small = downscale(rgb, scale)
        rows.append({"detector": "gray_otsu", "scale": scale, "f1": f1_of(gray_otsu(small))})
        for channel in ("h", "hd"):
            c = od_channel(small, channel)
            local = threshold_local(c, adaptive["block"], offset=0)
            cache = {}
            for factor in FACTORS:
                for min_od in MIN_ODS:
                    thr = nuclear_threshold(c, min_od, factor)
                    key = round(float(thr), 7)
                    if key not in cache:
                        mask = _clean(c > thr)
                        cache[key] = {
                            "otsu": f1_of(label(mask)),
                            "adaptive": f1_of(label(_clean((c > local) & (c > adaptive["floor"] * thr)))),
                            "watershed": {md: f1_of(split_touching(mask, md)) for md in MIN_DISTANCES}}
                    res = cache[key]
                    grid = {"scale": scale, "factor": factor, "min_od": min_od}
                    rows.append({"detector": f"{channel}_otsu", **grid, "f1": res["otsu"]})
                    rows.append({"detector": f"{channel}_adaptive", **grid, "f1": res["adaptive"]})
                    rows += [{"detector": f"{channel}_watershed", **grid, "min_distance": md, "f1": v}
                             for md, v in res["watershed"].items()]
    return rows


def _matched_features(args) -> list[pd.DataFrame]:
    """Positivity features of detected cells that match an expert point, with the expert's class."""
    item, params = args
    rgb, pos, neg = load(item)
    gt = np.vstack([pos, neg])
    gt_pos = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    out = []
    for det, p in params.items():
        small, lab = detect(rgb, det, p)
        r, c = match(gt, centroids(lab, rgb.shape))
        feats = cell_features(small, lab)
        out.append(pd.DataFrame({"detector": det, "positive": gt_pos[r],
                                 **{f: feats[f][c] for f in FEATURES}}))
    return out


def tune(items: list[dict], synthetic: dict, jobs: int) -> tuple[dict, pd.DataFrame]:
    adaptive = synthetic["adaptive"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for chunk in pool.map(_tune_one, [(it, adaptive) for it in items]) for r in chunk]
    sweep = pd.DataFrame(rows)
    params = {}
    for det in DETECTORS:
        keys = ["scale"] if det == "gray_otsu" else ["scale", "factor", "min_od"]
        keys = keys + (["min_distance"] if det.endswith("watershed") else [])
        mean = sweep[sweep.detector == det].groupby(keys).f1.mean()
        best = mean.idxmax()
        best = dict(zip(keys, best if isinstance(best, tuple) else (best,)))
        params[det] = {k: (int(v) if k == "min_distance" else float(v)) for k, v in best.items()}
        if det.endswith("adaptive"):
            params[det].update(adaptive)
    # positivity thresholds: highest balanced accuracy on matched training cells
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        feats = pd.concat([d for chunk in pool.map(_matched_features, [(it, params) for it in items]) for d in chunk])
    for det in DETECTORS:
        d = feats[feats.detector == det]
        params[det]["thresholds"] = {f: best_threshold(d[f].to_numpy(), d.positive.to_numpy()) for f in FEATURES}
    return params, sweep


def synthetic_params(synthetic: dict) -> dict:
    """The synthetic benchmark's pipeline unchanged: scale 1, hematoxylin only, ring positivity."""
    base = {"scale": 1.0, "factor": 1.0, "min_od": synthetic["min_od"]}
    thr = {"ring": synthetic["positivity_threshold"]}
    return {"gray_otsu": {"scale": 1.0, "thresholds": thr},
            "h_otsu": {**base, "thresholds": thr},
            "h_adaptive": {**base, **synthetic["adaptive"], "thresholds": thr},
            "h_watershed": {**base, "min_distance": synthetic["watershed_min_distance"], "thresholds": thr}}


# ----------------------------------------------------------------------------- evaluation
def _eval_one(args) -> tuple[list[dict], list[pd.DataFrame]]:
    item, settings = args
    rgb, pos, neg = load(item)
    gt = np.vstack([pos, neg])
    gt_pos = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    rows, cells = [], []
    for setting, params in settings.items():
        for det, p in params.items():
            small, lab = detect(rgb, det, p)
            cents = centroids(lab, rgb.shape)
            feats = cell_features(small, lab)
            for f, thr in p["thresholds"].items():
                rows.append({"image": item["name"], "setting": setting, "detector": det, "feature": f,
                             **score_image(pos, neg, cents, feats[f] > thr)})
            if setting == "real_tuned":
                r, c = match(gt, cents)
                cells.append(pd.DataFrame({"detector": det, "positive": gt_pos[r],
                                           **{f: feats[f][c] for f in FEATURES}}))
    return rows, cells


def evaluate(items: list[dict], settings: dict, jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        res = list(pool.map(_eval_one, [(it, settings) for it in items]))
    return pd.DataFrame([r for rows, _ in res for r in rows]), pd.concat([c for _, cs in res for c in cs])


def summarize(df: pd.DataFrame, cells: pd.DataFrame, settings: dict, n_tune: int) -> dict:
    out = {"dataset": "BCData (Ki-67)", "radius_px": RADIUS_PX, "n_tune_images": n_tune,
           "n_test_images": int(df.image.nunique()),
           "n_test_cells": int(df[(df.setting == "real_tuned") & (df.detector == "hd_watershed")
                                  & (df.feature == "nuclear")].n_gt.sum()),
           "params": settings, "overall": [], "feature_auc": {}}
    for (setting, det, feat), d in df.groupby(["setting", "detector", "feature"], sort=False):
        ok = d.dropna(subset=["pi_gt"])
        row = {"setting": setting, "detector": det, "label": DETECTOR_LABELS[det], "feature": feat,
               "count_ratio_pooled": float(d.n_pred.sum() / d.n_gt.sum()),
               "pi_pearson_r": float(pearsonr(ok.pi_gt, ok.pi_pred)[0]) if ok.pi_pred.std() > 0 else float("nan")}
        for k in ("f1", "precision", "recall", "f1_pos", "f1_neg", "class_acc"):
            row[k] = {"mean": float(d[k].mean()), "ci95": bootstrap_ci(d[k].dropna())}
        row["pi_abs_error"] = {"mean": float(ok.pi_error.abs().mean()), "ci95": bootstrap_ci(ok.pi_error.abs())}
        row["pi_bias"] = {"mean": float(ok.pi_error.mean()), "ci95": bootstrap_ci(ok.pi_error)}
        out["overall"].append(row)
    for det, d in cells.groupby("detector"):
        out["feature_auc"][det] = {f: auc(d[f].to_numpy(), d.positive.to_numpy()) for f in FEATURES}
    return out


def run(data: Path, synthetic: dict, out: Path, jobs: int | None = None, n_tune: int = N_TUNE,
        log=print) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    jobs = jobs or os.cpu_count() or 1
    train, test = list_images(data, "train"), list_images(data, "test")
    rng = np.random.default_rng(SEED)
    tune_items = [train[i] for i in sorted(rng.choice(len(train), min(n_tune, len(train)), replace=False))]
    log(f"BCData: tuning on {len(tune_items)} of {len(train)} training images, testing on {len(test)} test images")
    params, sweep = tune(tune_items, synthetic, jobs)
    settings = {"synthetic_tuned": synthetic_params(synthetic), "real_tuned": params}
    df, cells = evaluate(test, settings, jobs)
    summary = summarize(df, cells, settings, len(tune_items))
    out.mkdir(parents=True, exist_ok=True)
    df.round(5).to_csv(out / "records.csv", index=False)
    keys = ["detector", "scale", "factor", "min_od", "min_distance"]
    sweep.groupby(keys, dropna=False).f1.mean().reset_index().round(5).to_csv(out / "tuning_sweep.csv", index=False)
    cells.round(5).to_csv(out / "test_cells.csv.gz", index=False)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return df, cells, summary
