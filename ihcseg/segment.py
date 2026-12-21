"""Nucleus segmentation methods and DAB positivity scoring.

gray_otsu      : Otsu on inverted grayscale - the no-deconvolution baseline
hed_otsu       : colour deconvolution -> hematoxylin channel -> Otsu
hed_adaptive   : hematoxylin channel -> local (adaptive) threshold, gated by a global floor
hed_watershed  : hed_otsu mask -> distance transform -> peak markers -> watershed (splits touching nuclei)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2gray, rgb2hed
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_local, threshold_otsu
from skimage.measure import label
from skimage.morphology import disk
from skimage.segmentation import watershed
from skimage.transform import resize

MIN_AREA = 25  # px; anything smaller is noise at this magnification


def stain_channels(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hematoxylin and DAB optical-density channels via colour deconvolution."""
    hed = rgb2hed(rgb)
    return hed[..., 0], hed[..., 2]


def _clean(mask: np.ndarray) -> np.ndarray:
    """Open with a small disk, fill holes, drop specks (scipy only, stable across skimage versions)."""
    mask = ndi.binary_opening(mask, structure=disk(1))
    mask = ndi.binary_fill_holes(mask)
    lab, n = ndi.label(mask)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= MIN_AREA
    keep[0] = False
    return keep[lab]


def gray_otsu(rgb: np.ndarray) -> np.ndarray:
    dark = 1 - gaussian(rgb2gray(rgb), 1)
    return label(_clean(dark > threshold_otsu(dark)))


def _hematoxylin(rgb: np.ndarray) -> np.ndarray:
    return gaussian(stain_channels(rgb)[0], 1)


def nuclear_threshold(h: np.ndarray, min_od: float = 0.0, factor: float = 1.0) -> float:
    """Otsu's threshold (optionally scaled), but never below an absolute optical-density floor.

    Otsu assumes a bimodal histogram. On a sparse tile the nuclei cover only a
    few percent of the pixels, the histogram is essentially unimodal stroma, and
    Otsu splits the stroma texture itself into "foreground". The floor stops that.
    `factor` raises the cut when the background carries some hematoxylin too
    (e.g. eosin cross-talk in H&E); 1.0 is plain Otsu.
    """
    return max(factor * float(threshold_otsu(h)), min_od)


def hed_otsu(rgb: np.ndarray, min_od: float = 0.0, factor: float = 1.0) -> np.ndarray:
    h = _hematoxylin(rgb)
    return label(_clean(h > nuclear_threshold(h, min_od, factor)))


def hed_adaptive(rgb: np.ndarray, block: int = 31, floor: float = 1.0, min_od: float = 0.0,
                 factor: float = 1.0) -> np.ndarray:
    """Local threshold, gated by a fraction of the global threshold so it cannot fire in empty stroma."""
    h = _hematoxylin(rgb)
    gate = floor * nuclear_threshold(h, min_od, factor)
    return label(_clean((h > threshold_local(h, block, offset=0)) & (h > gate)))


def split_touching(mask: np.ndarray, min_distance: int) -> np.ndarray:
    """Distance transform -> one marker per local maximum -> watershed inside the mask."""
    dist = gaussian(ndi.distance_transform_edt(mask), 1)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=label(mask), exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    seg = watershed(-dist, markers, mask=mask)
    # drop fragments that ended up too small after splitting
    sizes = np.bincount(seg.ravel())
    small = np.where(sizes < MIN_AREA)[0]
    seg[np.isin(seg, small[small > 0])] = 0
    return _relabel(seg)


def hed_watershed(rgb: np.ndarray, min_distance: int = 4, min_od: float = 0.0, factor: float = 1.0) -> np.ndarray:
    h = _hematoxylin(rgb)
    return split_touching(_clean(h > nuclear_threshold(h, min_od, factor)), min_distance)


def downscale(rgb: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1:
        return rgb
    h, w = rgb.shape[:2]
    small = resize(rgb, (round(h / scale), round(w / scale)), anti_aliasing=True, preserve_range=True)
    return small.astype(np.uint8)


def upscale_labels(labels: np.ndarray, shape: tuple) -> np.ndarray:
    if labels.shape == tuple(shape[:2]):
        return labels
    return resize(labels, shape[:2], order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)


def at_scale(segment_fn, rgb: np.ndarray, scale: float) -> np.ndarray:
    """Segment a downsampled copy (nuclei ~scale x smaller) and map labels back to full size.

    The methods' fixed sizes (smoothing, minimum area, marker spacing) were set
    for nuclei of a given pixel size. Microscopes and magnifications differ, so
    rescaling the image is the simplest way to bring nuclei to that size.
    """
    if scale == 1:
        return segment_fn(rgb)
    return upscale_labels(segment_fn(downscale(rgb, scale)), rgb.shape)


def _relabel(seg: np.ndarray) -> np.ndarray:
    ids = np.unique(seg)
    ids = ids[ids > 0]
    lut = np.zeros(seg.max() + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[seg]


METHODS = {"gray_otsu": gray_otsu, "hed_otsu": hed_otsu, "hed_adaptive": hed_adaptive,
           "hed_watershed": hed_watershed}
LABELS = {"gray_otsu": "Grayscale + Otsu", "hed_otsu": "HED + Otsu", "hed_adaptive": "HED + adaptive",
          "hed_watershed": "HED + Otsu + watershed"}


def ring_dab(rgb: np.ndarray, instances: np.ndarray, width: int = 6) -> dict:
    """Mean DAB optical density in a ring around each nucleus (where membrane/cytoplasm stain sits)."""
    _, dab = stain_channels(rgb)
    nuclei = instances > 0
    out = {}
    slices = ndi.find_objects(instances)
    for i, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        pad = width + 1
        ys = slice(max(0, sl[0].start - pad), min(instances.shape[0], sl[0].stop + pad))
        xs = slice(max(0, sl[1].start - pad), min(instances.shape[1], sl[1].stop + pad))
        own = instances[ys, xs] == i
        ring = ndi.binary_dilation(own, disk(width)) & ~nuclei[ys, xs]
        out[i] = float(dab[ys, xs][ring].mean()) if ring.any() else 0.0
    return out


def classify_positive(rgb: np.ndarray, instances: np.ndarray, threshold: float) -> dict:
    return {i: v > threshold for i, v in ring_dab(rgb, instances).items()}
