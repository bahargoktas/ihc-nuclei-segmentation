"""Ki-67 module, tested on a tiny fake dataset with BCData's folder layout (the real data is not shipped)."""

import json

import h5py
import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage import io

from ihcseg.__main__ import main
from ihcseg.ki67 import auc, best_threshold, list_images, load, match, od_channel, score_image, segment_channel
from ihcseg.segment import _hematoxylin, hed_adaptive, hed_otsu, hed_watershed
from ihcseg.synth import make_tile


def _write_points(path, rc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["coordinates"] = np.asarray(rc, float).reshape(-1, 2)[:, ::-1]  # stored as (x, y)


@pytest.fixture
def fake_bcdata(tmp_path):
    root = tmp_path / "BCData"
    for split, seeds in (("train", (1, 2)), ("validation", (3,)), ("test", (4, 5))):
        (root / "images" / split).mkdir(parents=True)
        for seed in seeds:
            tile = make_tile(seed, n_nuclei=30)
            io.imsave(root / "images" / split / f"{seed}.png", tile.image, check_contrast=False)
            ids = np.arange(1, tile.instances.max() + 1)
            cents = np.array(ndi.center_of_mass(tile.instances > 0, tile.instances, ids))
            pos = np.array([tile.positive[i] for i in ids])
            for cls, sel in (("positive", pos), ("negative", ~pos)):
                _write_points(root / "annotations" / split / cls / f"{seed}.h5", cents[sel])
    return tmp_path  # the parent folder: find_root must step into BCData/


def test_loader_reads_xy_points_as_row_col(fake_bcdata):
    items = list_images(fake_bcdata, "test")
    assert [it["name"] for it in items] == ["4", "5"]
    rgb, pos, neg = load(items[0])
    tile = make_tile(4, n_nuclei=30)
    first = np.array(ndi.center_of_mass(tile.instances == 1))
    assert np.min(np.linalg.norm(np.vstack([pos, neg]) - first, axis=1)) < 1e-6


def test_channel_methods_match_the_hematoxylin_methods():
    rgb = make_tile(9, 40).image
    h = od_channel(rgb, "h")
    assert np.allclose(h, _hematoxylin(rgb))
    p = {"min_od": 0.026, "factor": 1.0, "block": 31, "floor": 1.0, "min_distance": 5}
    assert np.array_equal(segment_channel(h, "otsu", p), hed_otsu(rgb, 0.026))
    assert np.array_equal(segment_channel(h, "adaptive", p), hed_adaptive(rgb, 31, 1.0, 0.026))
    assert np.array_equal(segment_channel(h, "watershed", p), hed_watershed(rgb, 5, 0.026))


def test_point_matching_is_one_to_one_within_radius():
    gt = np.array([[10, 10], [10, 20], [50, 50]])
    pred = np.array([[11, 11], [12, 12], [80, 80]])
    r, c = match(gt, pred, radius=15)
    assert len(r) == 2 and len(set(c)) == 2  # two predictions, two different expert points; [80, 80] is too far


def test_score_image_counts_classes_and_index():
    pos = np.array([[10, 10]])
    neg = np.array([[50, 50], [90, 90], [130, 130]])
    cents = np.array([[10, 11], [50, 49], [90, 91]])
    s = score_image(pos, neg, cents, np.array([True, False, True]))
    assert s["tp"] == 3 and s["pi_gt"] == 25 and s["pi_pred"] == pytest.approx(200 / 3)
    assert s["class_acc"] == pytest.approx(2 / 3) and s["f1_pos"] == pytest.approx(2 / 3)


def test_auc_and_threshold_on_separable_values():
    v = np.r_[np.linspace(0, 1, 50), np.linspace(2, 3, 50)]
    y = np.r_[np.zeros(50, bool), np.ones(50, bool)]
    assert auc(v, y) == 1.0
    assert 1.0 <= best_threshold(v, y) < 2.0


def test_cli_ki67_on_fake_data(fake_bcdata, tmp_path):
    params = tmp_path / "synthetic_metrics.json"
    params.write_text(json.dumps({"tuned_params": {
        "min_od": 0.026, "adaptive": {"block": 31, "floor": 1.0}, "watershed_min_distance": 5,
        "positivity_threshold": 0.0292}}))
    out = tmp_path / "ki67"
    assert main(["ki67", "--data", str(fake_bcdata), "--out", str(out), "--params", str(params),
                 "--jobs", "1", "--tune-images", "2"]) == 0
    m = json.loads((out / "metrics.json").read_text())
    assert {r["setting"] for r in m["overall"]} == {"synthetic_tuned", "real_tuned"}
    assert len([r for r in m["overall"] if r["setting"] == "real_tuned"]) == 14  # 7 detectors x 2 features
    assert (out / "figures" / "ki67_summary.png").exists()
