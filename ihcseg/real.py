"""Validation on real tissue: the NuInsSeg dataset (H&E, manually outlined nuclei).

NuInsSeg (Mahbod et al., Scientific Data 2024) has 665 H&E patches of
512 x 512 px from 31 human and mouse organs, with every nucleus outlined by
hand and "vague areas" where the annotators could not decide. Download it
from https://www.kaggle.com/datasets/ipateam/nuinsseg and pass the extracted
folder with --data. The data is not redistributed here.

Protocol
--------
* Organ-level split: ~30% of organs (seeded) tune the parameters, the other
  organs are the test set, so no organ is seen during tuning.
* Two settings per method:
    synthetic-tuned : the parameters chosen on the synthetic IHC tiles, unchanged
    real-tuned      : scale, Otsu factor (and watershed spacing) re-tuned on the tuning organs
* Vague areas are ignored: instances that lie mostly inside them are dropped
  from both ground truth and prediction, and their pixels are not scored.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from skimage import io

from .metrics import bootstrap_ci, dice_iou, object_metrics
from skimage.filters import threshold_local
from skimage.measure import label

from .segment import (LABELS, _clean, _hematoxylin, at_scale, downscale, gray_otsu, hed_adaptive, hed_otsu,
                      hed_watershed, nuclear_threshold, split_touching, upscale_labels)

SPLIT_SEED = 7
TUNE_FRACTION = 0.3
SCALES = [1.0, 1.5, 2.0, 2.5, 3.0]
FACTORS = [1.0, 1.1, 1.2, 1.35]
MIN_DISTANCES = [3, 4, 5, 6, 8]
# Absolute hematoxylin floor. 0.026 is the value tuned on synthetic tiles; real H&E background
# sits around 0.05 because eosin leaks into the hematoxylin channel.
MIN_ODS = [0.026, 0.045, 0.055, 0.065, 0.075]
METHOD_ORDER = ["hed_watershed", "hed_otsu", "hed_adaptive", "gray_otsu"]


# ----------------------------------------------------------------------------- data
def list_images(root: Path) -> list[dict]:
    """One record per tissue image: organ, image path, label path, vague-area path (may be missing)."""
    root = Path(root)
    items = []
    for organ_dir in sorted(p for p in root.iterdir() if (p / "tissue images").is_dir()):
        for img in sorted((organ_dir / "tissue images").glob("*.png")):
            lab = organ_dir / "label masks modify" / f"{img.stem}.tif"
            if not lab.exists():
                continue
            vague = organ_dir / "vague areas" / "mask binary" / f"{img.stem}.png"
            items.append({"organ": organ_dir.name, "name": img.stem, "image": str(img), "labels": str(lab),
                          "vague": str(vague) if vague.exists() else None})
    if not items:
        raise FileNotFoundError(f"No NuInsSeg images found under {root}")
    return items


def load(item: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = io.imread(item["image"])[..., :3].astype(np.uint8)
    gt = io.imread(item["labels"]).astype(np.int32)
    vague = io.imread(item["vague"]) > 0 if item["vague"] else np.zeros(gt.shape, bool)
    if vague.ndim == 3:
        vague = vague[..., 0]
    return rgb, gt, vague


def organ_split(items: list[dict], fraction: float = TUNE_FRACTION, seed: int = SPLIT_SEED) -> tuple[list, list]:
    """Shuffle organs and take them for tuning until ~fraction of the images is reached."""
    organs = sorted({it["organ"] for it in items})
    rng = np.random.default_rng(seed)
    rng.shuffle(organs)
    counts = {o: sum(it["organ"] == o for it in items) for o in organs}
    tune, total = [], 0
    for o in organs:
        if total >= fraction * len(items):
            break
        tune.append(o)
        total += counts[o]
    return sorted(tune), sorted(set(organs) - set(tune))


# ----------------------------------------------------------------------------- scoring
def drop_vague(labels: np.ndarray, vague: np.ndarray) -> np.ndarray:
    """Remove instances with more than half of their area inside a vague region."""
    if not vague.any() or labels.max() == 0:
        return labels
    area = np.bincount(labels.ravel(), minlength=labels.max() + 1)
    inside = np.bincount(labels[vague], minlength=labels.max() + 1)
    bad = np.where((inside > 0.5 * area) & (np.arange(len(area)) > 0))[0]
    out = labels.copy()
    out[np.isin(out, bad)] = 0
    return out


def score(gt: np.ndarray, pred: np.ndarray, vague: np.ndarray) -> dict:
    g, p = drop_vague(gt, vague), drop_vague(pred, vague)
    keep = ~vague
    dice, _ = dice_iou(np.where(keep, g, 0), np.where(keep, p, 0))
    return {"dice": dice, **object_metrics(g, p)}


def segmenters(params: dict) -> dict:
    """Callables image -> labels for one parameter set (both settings share this form)."""
    def ws(rgb):
        p = params["hed_watershed"]
        return at_scale(lambda im: hed_watershed(im, p["min_distance"], p["min_od"], p["factor"]), rgb, p["scale"])

    def otsu(rgb):
        p = params["hed_otsu"]
        return at_scale(lambda im: hed_otsu(im, p["min_od"], p["factor"]), rgb, p["scale"])

    def adaptive(rgb):
        p = params["hed_adaptive"]
        return at_scale(lambda im: hed_adaptive(im, p["block"], p["floor"], p["min_od"], p["factor"]), rgb, p["scale"])

    def gray(rgb):
        return at_scale(gray_otsu, rgb, params["gray_otsu"]["scale"])

    return {"hed_watershed": ws, "hed_otsu": otsu, "hed_adaptive": adaptive, "gray_otsu": gray}


def synthetic_params(synthetic: dict) -> dict:
    """Parameters exactly as tuned on the synthetic tiles (scale 1, plain Otsu)."""
    od = synthetic["min_od"]
    return {"hed_watershed": {"scale": 1.0, "factor": 1.0, "min_od": od,
                              "min_distance": synthetic["watershed_min_distance"]},
            "hed_otsu": {"scale": 1.0, "factor": 1.0, "min_od": od},
            "hed_adaptive": {"scale": 1.0, "factor": 1.0, "min_od": od, **synthetic["adaptive"]},
            "gray_otsu": {"scale": 1.0}}


# ----------------------------------------------------------------------------- tuning
def _tune_one(args) -> list[dict]:
    """Every grid point for one tuning image (run in a worker process).

    Shared work is computed once: the downscaled image and its hematoxylin
    channel per scale, the foreground mask per threshold factor.
    """
    item, synthetic = args
    rgb, gt, vague = load(item)
    ad = synthetic["adaptive"]
    rows = []
    for scale in SCALES:
        small = downscale(rgb, scale)
        up = lambda lab: upscale_labels(lab, rgb.shape)  # noqa: E731
        rows.append({"method": "gray_otsu", "scale": scale, **_pq(gt, up(gray_otsu(small)), vague)})
        h = _hematoxylin(small)
        local = threshold_local(h, ad["block"], offset=0)
        by_threshold = {}  # different (factor, floor) pairs often land on the same threshold
        for factor in FACTORS:
            for min_od in MIN_ODS:
                thr = nuclear_threshold(h, min_od, factor)
                key = round(float(thr), 7)
                if key not in by_threshold:
                    mask = _clean(h > thr)
                    by_threshold[key] = {
                        "hed_otsu": _pq(gt, up(label(mask)), vague),
                        "hed_adaptive": _pq(gt, up(label(_clean((h > local) & (h > ad["floor"] * thr)))), vague),
                        "ws": {md: _pq(gt, up(split_touching(mask, md)), vague) for md in MIN_DISTANCES}}
                res = by_threshold[key]
                grid = {"scale": scale, "factor": factor, "min_od": min_od}
                rows.append({"method": "hed_otsu", **grid, **res["hed_otsu"]})
                rows.append({"method": "hed_adaptive", **grid, **res["hed_adaptive"]})
                rows += [{"method": "hed_watershed", **grid, "min_distance": md, **v} for md, v in res["ws"].items()]
    return rows


def _pq(gt, pred, vague) -> dict:
    s = score(gt, pred, vague)
    return {"pq": s["pq"], "f1": s["f1"]}


def tune(items: list[dict], synthetic: dict, jobs: int) -> tuple[dict, pd.DataFrame]:
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for chunk in pool.map(_tune_one, [(it, synthetic) for it in items]) for r in chunk]
    df = pd.DataFrame(rows)
    keys = {"gray_otsu": ["scale"], "hed_otsu": ["scale", "factor", "min_od"],
            "hed_adaptive": ["scale", "factor", "min_od"], "hed_watershed": ["scale", "factor", "min_od", "min_distance"]}
    params = {}
    for m, k in keys.items():
        mean = df[df.method == m].groupby(k).pq.mean()
        best = dict(zip(k, mean.idxmax() if len(k) > 1 else (mean.idxmax(),)))
        best = {kk: (int(v) if kk == "min_distance" else float(v)) for kk, v in best.items()}
        params[m] = best
    params["hed_adaptive"].update(synthetic["adaptive"])
    return params, df


# ----------------------------------------------------------------------------- evaluation
def _eval_one(args) -> list[dict]:
    item, settings = args
    rgb, gt, vague = load(item)
    rows = []
    for setting, params in settings.items():
        for method, fn in segmenters(params).items():
            s = score(gt, fn(rgb), vague)
            rows.append({"organ": item["organ"], "image": item["name"], "setting": setting, "method": method, **s})
    return rows


def evaluate(items: list[dict], settings: dict, jobs: int) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for chunk in pool.map(_eval_one, [(it, settings) for it in items]) for r in chunk]
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, settings: dict, tune_organs: list, test_organs: list, n_tune_images: int) -> dict:
    out = {"dataset": "NuInsSeg (H&E)", "tune_organs": tune_organs, "test_organs": test_organs,
           "n_tune_images": n_tune_images, "n_test_images": int(df.image.nunique()),
           "n_test_nuclei": int(df[(df.setting == "real_tuned") & (df.method == "hed_watershed")].n_gt.sum()),
           "params": settings, "overall": {}, "by_organ": {}}
    for setting in settings:
        out["overall"][setting] = {}
        for m in METHOD_ORDER:
            d = df[(df.setting == setting) & (df.method == m)]
            out["overall"][setting][m] = {"label": LABELS[m], **{
                k: {"mean": float(d[k].mean()), "ci95": bootstrap_ci(d[k])}
                for k in ("dice", "f1", "pq", "precision", "recall")},
                # per-image relative errors explode on near-empty images, so counts are reported
                # as the pooled ratio (all predicted / all expert nuclei) and the median per-image error
                "count_ratio_pooled": float(d.n_pred.sum() / max(d.n_gt.sum(), 1)),
                "count_error_median": float(d.count_error_rel.median())}
    best = df[(df.setting == "real_tuned") & (df.method == "hed_watershed")]
    out["by_organ"] = {o: {"pq": float(g.pq.mean()), "f1": float(g.f1.mean()), "n_images": int(len(g))}
                       for o, g in best.groupby("organ")}
    return out


def sweep_mean(sweep: pd.DataFrame) -> pd.DataFrame:
    """Mean PQ and F1 over the tuning images for every grid point."""
    keys = ["method", "scale", "factor", "min_od", "min_distance"]
    return sweep.groupby(keys, dropna=False)[["pq", "f1"]].mean().reset_index()


def run(data: Path, synthetic: dict, out: Path, jobs: int | None = None, log=print) -> tuple[pd.DataFrame, dict]:
    jobs = jobs or os.cpu_count() or 1
    items = list_images(data)
    tune_organs, test_organs = organ_split(items)
    tune_items = [it for it in items if it["organ"] in tune_organs]
    test_items = [it for it in items if it["organ"] in test_organs]
    log(f"{len(items)} images, {len({i['organ'] for i in items})} organs -> tuning {len(tune_items)} images "
        f"({len(tune_organs)} organs), test {len(test_items)} images ({len(test_organs)} organs)")
    real_params, sweep = tune(tune_items, synthetic, jobs)
    settings = {"synthetic_tuned": synthetic_params(synthetic), "real_tuned": real_params}
    df = evaluate(test_items, settings, jobs)
    summary = summarize(df, settings, tune_organs, test_organs, len(tune_items))
    out.mkdir(parents=True, exist_ok=True)
    df.round(5).to_csv(out / "records.csv", index=False)
    sweep_mean(sweep).round(5).to_csv(out / "tuning_sweep.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return df, summary
