"""Real-data module, tested on a tiny fake dataset with NuInsSeg's folder layout (the real data is not shipped)."""

import json

import numpy as np
import pytest
from skimage import io

from ihcseg.__main__ import main
from ihcseg.real import drop_vague, list_images, load, organ_split
from ihcseg.segment import at_scale, hed_otsu
from ihcseg.synth import make_tile


@pytest.fixture
def fake_nuinsseg(tmp_path):
    root = tmp_path / "NuInsSeg"
    for o, organ in enumerate(("human testorgan", "mouse otherorgan")):
        for k in range(2):
            name = f"{organ.split()[1]}_{k + 1:02d}"
            tile = make_tile(100 + 10 * o + k, n_nuclei=25)
            for sub in ("tissue images", "label masks modify", "vague areas/mask binary"):
                (root / organ / sub).mkdir(parents=True, exist_ok=True)
            io.imsave(root / organ / "tissue images" / f"{name}.png", tile.image, check_contrast=False)
            io.imsave(root / organ / "label masks modify" / f"{name}.tif", tile.instances.astype(np.uint16),
                      check_contrast=False)
            if k == 0:  # second image has no vague-area file, which must be allowed
                vague = np.zeros(tile.instances.shape, np.uint8)
                vague[:40, :40] = 255
                io.imsave(root / organ / "vague areas" / "mask binary" / f"{name}.png", vague, check_contrast=False)
    return root


def test_loader_reads_the_nuinsseg_layout(fake_nuinsseg):
    items = list_images(fake_nuinsseg)
    assert len(items) == 4
    assert sum(it["vague"] is None for it in items) == 2
    rgb, gt, vague = load(items[0])
    assert rgb.shape == (256, 256, 3) and gt.dtype == np.int32 and vague.dtype == bool


def test_organ_split_keeps_organs_apart(fake_nuinsseg):
    items = list_images(fake_nuinsseg)
    tune, test = organ_split(items)
    assert tune and test and not set(tune) & set(test)


def test_drop_vague_removes_only_instances_mostly_inside():
    labels = np.zeros((20, 20), np.int32)
    labels[0:4, 0:4] = 1      # fully inside the vague region
    labels[0:4, 6:10] = 2     # 25% inside
    labels[10:14, 10:14] = 3  # outside
    vague = np.zeros((20, 20), bool)
    vague[0:4, 0:7] = True
    assert set(np.unique(drop_vague(labels, vague))) == {0, 2, 3}


def test_scaling_keeps_the_image_size():
    rgb = make_tile(3, 40).image
    assert at_scale(hed_otsu, rgb, 2.0).shape == rgb.shape[:2]
    assert np.array_equal(at_scale(hed_otsu, rgb, 1.0), hed_otsu(rgb))


def test_cli_nuinsseg_on_fake_data(fake_nuinsseg, tmp_path):
    params = tmp_path / "synthetic_metrics.json"
    params.write_text(json.dumps({
        "tuned_params": {"min_od": 0.026, "adaptive": {"block": 31, "floor": 1.0}, "watershed_min_distance": 5,
                         "positivity_threshold": 0.03},
        "overall": {"hed_watershed": {"pq": {"mean": 0.65}}}}))
    out = tmp_path / "real"
    assert main(["nuinsseg", "--data", str(fake_nuinsseg), "--out", str(out), "--params", str(params),
                 "--jobs", "1"]) == 0
    m = json.loads((out / "metrics.json").read_text())
    assert set(m["overall"]) == {"synthetic_tuned", "real_tuned"}
    assert (out / "figures" / "real_overall.png").exists()
