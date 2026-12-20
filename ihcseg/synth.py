"""Synthetic IHC tiles with exact nucleus masks.

The tiles imitate a membrane-marker IHC stain (e.g. HER2-like): hematoxylin
(blue) counterstains every nucleus, and DAB (brown) marks the membrane and
cytoplasm of positive tumour cells. Colours are produced with the Beer-Lambert
model in stain optical-density space (skimage's `hed2rgb`), so colour
deconvolution with `rgb2hed` is the physically correct inverse.

Two nucleus types are drawn:
  * tumour nuclei   - larger, rounder, paler, with chromatin texture
  * stromal nuclei  - small, elongated, dark
Nuclei may touch or overlap; the instance mask keeps the nucleus drawn last
on top, which is how an annotator would label an overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.color import hed2rgb
from skimage.draw import polygon as draw_polygon

SIZE = 256


@dataclass
class Tile:
    image: np.ndarray        # RGB uint8, SIZE x SIZE x 3
    instances: np.ndarray    # int32 instance labels, 0 = background
    positive: dict           # instance id -> bool (DAB-positive cell)
    kind: dict               # instance id -> "tumour" | "stromal"
    params: dict


def _smooth_noise(rng, shape, sigma, anisotropy=1.0):
    n = rng.normal(0, 1, shape)
    n = gaussian_filter(n, (sigma, sigma * anisotropy))
    return n / (n.std() + 1e-9)


def _blob(cx, cy, a, b, theta, rng, wobble=0.12, n=40):
    """Irregular ellipse outline: radius perturbed by a few low-frequency harmonics."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + sum(rng.normal(0, wobble / k) * np.cos(k * t + rng.uniform(0, 2 * np.pi)) for k in (2, 3, 4))
    x, y = a * r * np.cos(t), b * r * np.sin(t)
    ct, st = np.cos(theta), np.sin(theta)
    return cx + x * ct - y * st, cy + x * st + y * ct


def _fill(xs, ys) -> tuple[np.ndarray, np.ndarray]:
    rr, cc = draw_polygon(ys, xs, shape=(SIZE, SIZE))
    return rr, cc


def make_tile(seed: int, n_nuclei: int | None = None, positivity: float | None = None) -> Tile:
    rng = np.random.default_rng(seed)
    n = int(n_nuclei if n_nuclei is not None else rng.integers(15, 80))
    pos_rate = float(positivity if positivity is not None else rng.uniform(0.2, 0.8))
    tumour_frac = rng.uniform(0.5, 0.8)

    # fibrous stroma: anisotropic texture with occasional darker fibres
    fibres = np.clip(0.5 + 0.4 * _smooth_noise(rng, (SIZE, SIZE), 1.5, 5.0), 0, 1)
    H = 0.004 + 0.010 * fibres ** 2
    D = np.zeros((SIZE, SIZE))
    E = np.zeros((SIZE, SIZE))
    instances = np.zeros((SIZE, SIZE), np.int32)
    positive, kind = {}, {}

    # tumour cells cluster in 1-3 nests; stromal cells are scattered. Rejection sampling with a soft
    # minimum spacing lets dense tiles touch and overlap, as in real tissue.
    nests = rng.uniform(40, SIZE - 40, (int(rng.integers(1, 4)), 2))
    centres, types = [], []
    attempts = 0
    while len(centres) < n and attempts < 40000:
        attempts += 1
        is_tumour = rng.random() < tumour_frac
        if is_tumour:
            c = nests[rng.integers(len(nests))] + rng.normal(0, 38, 2)
        else:
            c = rng.uniform(6, SIZE - 6, 2)
        if not (6 <= c[0] <= SIZE - 6 and 6 <= c[1] <= SIZE - 6):
            continue
        if all(np.hypot(*(c - p)) > 9 for p in centres):
            centres.append(c)
            types.append(is_tumour)
    n_drawn = len(centres)

    chromatin = _smooth_noise(rng, (SIZE, SIZE), 1.0)
    for i, ((cx, cy), is_tumour) in enumerate(zip(centres, types), start=1):
        theta = rng.uniform(0, np.pi)
        if is_tumour:
            a, b = rng.uniform(7, 10), rng.uniform(5.5, 8)
            conc = rng.uniform(0.022, 0.04)
            kind[i] = "tumour"
            positive[i] = bool(rng.random() < pos_rate)
            if positive[i]:  # brown membrane ring + faint cytoplasm around the nucleus
                scale = rng.uniform(1.7, 2.2)
                xs, ys = _blob(cx, cy, a * scale, b * scale, theta, rng, wobble=0.15)
                rr, cc = _fill(xs, ys)
                cell = np.zeros((SIZE, SIZE), bool)
                cell[rr, cc] = True
                inner = np.zeros((SIZE, SIZE), bool)
                xs2, ys2 = _blob(cx, cy, a * (scale - 0.35), b * (scale - 0.35), theta, rng, wobble=0.05)
                rr2, cc2 = _fill(xs2, ys2)
                inner[rr2, cc2] = True
                D[cell] += rng.uniform(0.015, 0.035)
                D[cell & ~inner] += rng.uniform(0.06, 0.13)
        else:
            a, b = rng.uniform(8, 13), rng.uniform(2.5, 4)
            conc = rng.uniform(0.045, 0.07)
            kind[i] = "stromal"
            positive[i] = False
        xs, ys = _blob(cx, cy, a, b, theta, rng)
        rr, cc = _fill(xs, ys)
        if len(rr) == 0:
            continue
        H[rr, cc] += conc * (1 + 0.18 * chromatin[rr, cc])  # optical density adds where nuclei overlap
        instances[rr, cc] = i  # drawn last = on top

    # drop ids that were completely covered by later nuclei
    present = set(np.unique(instances)) - {0}
    positive = {k: v for k, v in positive.items() if k in present}
    kind = {k: v for k, v in kind.items() if k in present}

    # microscope: optical blur, uneven illumination, sensor noise
    D *= 1 + 0.25 * _smooth_noise(rng, (SIZE, SIZE), 1.5)
    hed = np.stack([H, E, np.clip(D, 0, None)], axis=-1)
    psf = rng.uniform(0.6, 1.2)
    hed = gaussian_filter(hed, (psf, psf, 0))
    rgb = hed2rgb(hed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    vignette = 1 - rng.uniform(0.0, 0.1) * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 4
    rgb = rgb * vignette[..., None]
    noise_sigma = rng.uniform(2, 5)
    rgb = rgb * 255 + rng.normal(0, noise_sigma, rgb.shape)
    image = np.clip(rgb, 0, 255).astype(np.uint8)

    params = {"n_requested": n, "n_drawn": n_drawn, "n_visible": len(present), "positivity_rate": pos_rate,
              "tumour_fraction": float(tumour_frac), "psf_sigma": float(psf), "noise_sigma": float(noise_sigma)}
    return Tile(image=image, instances=instances, positive=positive, kind=kind, params=params)
