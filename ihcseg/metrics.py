"""Pixel- and object-level segmentation metrics, as used in nuclear segmentation challenges."""

from __future__ import annotations

import numpy as np

IOU_MATCH = 0.5  # above 0.5 a GT nucleus can match at most one prediction, so matching is unique


def dice_iou(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    g, p = gt > 0, pred > 0
    inter = np.logical_and(g, p).sum()
    union = np.logical_or(g, p).sum()
    total = g.sum() + p.sum()
    dice = 2 * inter / total if total else 1.0
    iou = inter / union if union else 1.0
    return float(dice), float(iou)


def match_instances(gt: np.ndarray, pred: np.ndarray) -> list[tuple[int, int, float]]:
    """(gt_id, pred_id, IoU) for every pair with IoU > 0.5."""
    g, p = gt.ravel(), pred.ravel()
    both = (g > 0) & (p > 0)
    if not both.any():
        return []
    pairs, inter = np.unique(np.stack([g[both], p[both]]), axis=1, return_counts=True)
    g_area = np.bincount(g, minlength=gt.max() + 1)
    p_area = np.bincount(p, minlength=pred.max() + 1)
    out = []
    for (gi, pi), n in zip(pairs.T, inter):
        iou = n / (g_area[gi] + p_area[pi] - n)
        if iou > IOU_MATCH:
            out.append((int(gi), int(pi), float(iou)))
    return out


def object_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Object-level detection F1 and Panoptic Quality (PQ = segmentation quality x recognition quality)."""
    n_gt = len(np.unique(gt)) - (1 if (gt == 0).any() else 0)
    n_pred = len(np.unique(pred)) - (1 if (pred == 0).any() else 0)
    matches = match_instances(gt, pred)
    tp = len(matches)
    fp, fn = n_pred - tp, n_gt - tp
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
    sq = float(np.mean([m[2] for m in matches])) if matches else 0.0
    return {"n_gt": n_gt, "n_pred": n_pred, "tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "sq": sq, "pq": sq * f1,
            "count_error_rel": (n_pred - n_gt) / n_gt if n_gt else 0.0}


def positivity_index(labels: dict) -> float:
    """Share of nuclei scored DAB-positive (the quantity a pathologist reports, in %)."""
    return 100.0 * sum(labels.values()) / len(labels) if labels else 0.0


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0) -> list[float]:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (n_boot, len(v)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
