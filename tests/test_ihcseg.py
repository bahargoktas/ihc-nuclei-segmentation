import csv
import json

import numpy as np
import pytest
from skimage.color import hed2rgb
from skimage.draw import disk as draw_disk

from ihcseg.__main__ import main
from ihcseg.metrics import dice_iou, object_metrics, positivity_index
from ihcseg.segment import hed_otsu, hed_watershed, ring_dab, stain_channels
from ihcseg.synth import SIZE, make_tile


def test_tile_is_deterministic_and_labels_are_consistent():
    a, b = make_tile(7, 40), make_tile(7, 40)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.instances, b.instances)
    ids = set(np.unique(a.instances)) - {0}
    assert ids == set(a.positive) == set(a.kind)
    assert a.image.shape == (SIZE, SIZE, 3) and a.image.dtype == np.uint8


def test_colour_deconvolution_separates_the_two_stains():
    t = make_tile(3, 40)
    h, _ = stain_channels(t.image)
    assert h[t.instances > 0].mean() > 2 * h[t.instances == 0].mean()
    ring = ring_dab(t.image, t.instances)
    pos = [v for i, v in ring.items() if t.positive[i]]
    neg = [v for i, v in ring.items() if not t.positive[i]]
    assert np.mean(pos) > 2 * np.mean(neg)


def test_metrics_on_perfect_and_empty_predictions():
    t = make_tile(5, 30)
    perfect = object_metrics(t.instances, t.instances)
    assert perfect["f1"] == 1.0 and perfect["pq"] == pytest.approx(1.0)
    assert dice_iou(t.instances, t.instances) == (1.0, 1.0)
    empty = object_metrics(t.instances, np.zeros_like(t.instances))
    assert empty["f1"] == 0.0 and empty["count_error_rel"] == -1.0


def test_a_merged_pair_counts_as_errors():
    gt = np.zeros((40, 60), np.int32)
    gt[10:30, 5:25], gt[10:30, 30:50] = 1, 2  # equal size: each has IoU exactly 0.5 with the merged blob
    merged = (gt > 0).astype(np.int32)
    m = object_metrics(gt, merged)
    assert m["tp"] == 0 and m["fn"] == 2 and m["fp"] == 1


def _two_touching_nuclei() -> tuple[np.ndarray, np.ndarray]:
    hed = np.zeros((80, 100, 3))
    gt = np.zeros((80, 100), np.int32)
    for k, cx in enumerate((38, 58), start=1):
        rr, cc = draw_disk((40, cx), 11, shape=gt.shape)
        hed[rr, cc, 0] += 0.04
        gt[rr, cc] = k
    return (hed2rgb(hed) * 255).astype(np.uint8), gt


def test_watershed_splits_touching_nuclei_that_otsu_merges():
    rgb, gt = _two_touching_nuclei()
    assert hed_otsu(rgb).max() == 1
    split = hed_watershed(rgb, min_distance=5)
    assert split.max() == 2
    assert object_metrics(gt, split)["f1"] == 1.0


def test_absolute_floor_stops_otsu_from_segmenting_stroma():
    # development tile 20001: 10 nuclei in dense, dark stroma, where plain Otsu "finds" dozens
    t = make_tile(20_001, 10)
    n_true = len(np.unique(t.instances)) - 1
    assert hed_otsu(t.image, min_od=0.0).max() > 3 * n_true
    assert hed_otsu(t.image, min_od=0.026).max() <= 1.5 * n_true


def test_positivity_index():
    assert positivity_index({1: True, 2: False, 3: True, 4: False}) == 50.0
    assert positivity_index({}) == 0.0


def test_cli_benchmark_smoke(tmp_path):
    assert main(["benchmark", "--per-density", "1", "--tune-tiles", "6", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert set(m["overall"]) == {"hed_watershed", "hed_otsu", "hed_adaptive", "gray_otsu"}
    assert (tmp_path / "figures" / "density_stress.png").exists()


def test_cli_segment_demo_writes_table(tmp_path):
    out, table = tmp_path / "overlay.png", tmp_path / "nuclei.csv"
    assert main(["segment", "--demo", "--out", str(out), "--csv", str(table), "--params", str(tmp_path / "none.json")]) == 0
    rows = list(csv.DictReader(table.open()))
    assert out.exists() and len(rows) > 50
    assert {"id", "area_px", "ring_dab_od", "positive"} <= set(rows[0])
