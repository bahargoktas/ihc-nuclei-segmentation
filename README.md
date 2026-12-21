# IHC Nuclei Segmentation

Classical nucleus segmentation and DAB positivity scoring for immunohistochemistry (IHC) images. The methods are **benchmarked on synthetic tiles with exact nucleus masks**, **stress-tested against crowding**, and then validated on two expert-annotated real datasets: **665 H&E images from 31 organs** (NuInsSeg, nucleus outlines) and **1,338 Ki-67 breast-cancer images** (BCData, positive and negative tumour cells).

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![scikit-image](https://img.shields.io/badge/scikit--image-0.22%2B-orange) ![tests](https://img.shields.io/badge/tests-pytest-green)

## Why this project

Counting nuclei and the share of stained (DAB-positive) cells is everyday work in digital pathology. It is the basis of the Ki-67 index and of hormone-receptor and HER2 scoring. Classical pipelines (colour deconvolution, thresholding, watershed) are still widely used, but they are rarely **measured**: real slides almost never come with a mask for every nucleus.

So this project builds tiles where the truth is known exactly. It then asks four questions:

1. How much does colour deconvolution matter?
2. How much does watershed splitting help?
3. How does each method degrade as nuclei crowd together?
4. Is the positivity index trustworthy?

A fifth question checks the whole approach: **do the synthetic results carry over to real, expert-annotated tissue?** The answer is mostly no. The two real-data sections ([NuInsSeg](#real-data-validation-nuinsseg) for segmentation, [BCData](#real-data-validation-bcdata-ki-67) for the Ki-67 index) measure by how much and why, and what fixes it.

## Synthetic IHC tiles

`ihcseg/synth.py` imitates a membrane-marker stain:

- **Hematoxylin** (blue) marks every nucleus.
- **DAB** (brown) marks the membrane and cytoplasm of positive tumour cells.

Colours are produced with the **Beer–Lambert model in stain optical-density space** (`skimage.color.hed2rgb`). That makes colour deconvolution with `rgb2hed` the exact physical inverse.

| Element | How it is drawn |
|---|---|
| Tumour nuclei | Larger, rounder, paler, with chromatin texture; clustered in 1–3 nests |
| Stromal nuclei | Small, elongated, dark; scattered through fibrous stroma |
| DAB-positive cells | Brown membrane ring plus faint cytoplasm. The positivity rate is drawn per tile (20–80% of tumour cells) |
| Crowding | Nuclei may touch and overlap. Overlapping stain adds up, and the mask keeps the top nucleus |
| Microscope | Optical blur (σ 0.6–1.2 px), uneven illumination, sensor noise (σ 2–5) |

Each tile is 256 × 256 px with an exact instance mask, the positive/negative label of every nucleus and its type.

## Methods

| Method | Pipeline |
|---|---|
| Grayscale + Otsu | Inverted grayscale → Otsu → clean-up → connected components (*no-deconvolution baseline*) |
| HED + Otsu | Colour deconvolution → hematoxylin channel → Otsu (with an absolute floor, see below) → components |
| HED + adaptive | Hematoxylin → local threshold, gated by the global threshold |
| **HED + Otsu + watershed** | HED + Otsu mask → distance transform → peak markers → watershed, which splits touching nuclei |

**Positivity.** Each detected nucleus is scored DAB-positive when the mean DAB density in a 6 px ring around it exceeds a threshold. The **positivity index (PI)** is the percentage of nuclei scored positive.

## Evaluation protocol

- **Tuning set:** 60 tiles with density log-uniform between 8 and 100 nuclei. Every free parameter is chosen here by mean Panoptic Quality:

  | Parameter | Chosen value |
  |---|---|
  | Otsu floor | 0.026 OD |
  | Adaptive block / gate | 31 px / 1.0 × global threshold |
  | Watershed `min_distance` | 5 px |
  | DAB ring threshold | 0.029 OD (92.5% accuracy on the tuning tiles) |

- **Test set:** 150 fresh tiles, 30 at each density of 10, 25, 45, 70 and 100 nuclei per tile. Seeds start at 30,000 and were never used during development.
- **Metrics:**
  - pixel Dice;
  - object F1 (a detection matches a nucleus at IoU > 0.5);
  - **Panoptic Quality** (PQ = segmentation quality × recognition quality, the standard nuclear-segmentation score);
  - relative count error;
  - absolute PI error in percentage points.

  Every number has a 95% bootstrap CI over tiles.

**A failure found during development.** The first test run (seeds 20,000+) showed a failure on 2 of 30 sparse tiles: plain Otsu "found" 62 and 81 nuclei in tiles that contained 10. In those tiles the nuclei covered about 2% of the pixels and the stroma was dense. The hematoxylin histogram was therefore essentially one-peaked, and Otsu (which assumes two peaks) dropped to about 0.016 OD instead of the usual ~0.024. It then cut the stroma texture itself into foreground.

The fix is an **absolute floor under Otsu's threshold**. It was selected only on the tuning tiles: the highest floor that does not lower mean PQ, which was 0.026. At that value the worst tuning tile's count error falls from +192% to +15% (`tuning.png`). Because this test set had influenced the design, it was retired as a development set. **Every result below comes from the fresh test set.**

## Results

### All 150 test tiles

| Method | Dice | Object F1 | Panoptic Quality | Count error | PI error (pp) | Time / tile |
|---|---|---|---|---|---|---|
| **HED + Otsu + watershed** | **0.901** (0.897–0.905) | **0.821** (0.801–0.840) | **0.654** (0.636–0.672) | **−11.2%** (−13.9 to −8.3) | 6.4 (5.6–7.2) | 16.5 ms |
| HED + adaptive | 0.896 (0.891–0.900) | 0.695 (0.666–0.722) | 0.558 (0.533–0.581) | −25.1% (−28.2 to −21.7) | 4.9 (4.3–5.5) | 8.7 ms |
| HED + Otsu | 0.901 (0.897–0.905) | 0.659 (0.630–0.688) | 0.526 (0.501–0.550) | −29.3% (−32.9 to −25.5) | 4.8 (4.2–5.5) | 6.6 ms |
| Grayscale + Otsu | 0.656 (0.639–0.672) | 0.429 (0.407–0.451) | 0.351 (0.332–0.370) | −41.2% (−47.2 to −33.9) | 30.6 (28.4–33.1) | 5.6 ms |

![Method comparison](results/figures/method_comparison.png)

- **Colour deconvolution is the biggest single win.** In grayscale, the brown membranes are as dark as the nuclei, so the baseline outlines whole cells or membranes instead of nuclei. Dice is 0.656 against 0.901 for every hematoxylin-based method. Because positive cells are segmented as large brown blobs, the PI is off by 30.6 points.
- **Watershed fixes objects, not pixels.** HED + Otsu and the watershed share the same foreground mask, hence the identical Dice of 0.901. Splitting touching nuclei raises object F1 from 0.659 to 0.821 and PQ from 0.526 to 0.654, and cuts the undercount from −29.3% to −11.2%.
- **Adaptive thresholding sits in between.** Local thresholds separate some touching nuclei, but far fewer than the watershed.

![Example tile](results/figures/examples.png)

### Stress test: crowding

![Density stress test](results/figures/density_stress.png)

| Nuclei per tile | 10 | 25 | 45 | 70 | 100 |
|---|---|---|---|---|---|
| F1, watershed | 0.917 | 0.898 | 0.843 | 0.777 | 0.669 |
| F1, HED + Otsu | 0.844 | 0.787 | 0.678 | 0.553 | 0.434 |
| Count error, watershed | +7.7% | −6.8% | −11.3% | −17.0% | −28.4% |
| Count error, HED + Otsu | −0.3% | −18.8% | −29.3% | −41.0% | −56.8% |

- **Every method degrades as nuclei crowd.** Merged nuclei turn into undercounting. The watershed's advantage grows with density: +0.07 F1 at 10 nuclei, +0.24 at 100.
- **Watershed over-splits sparse tiles slightly** (+7.7% at 10 nuclei). Long stromal nuclei have more than one peak in the distance transform. The tuning sweep shows this trade-off directly: a smaller `min_distance` splits more.

![Parameter tuning](results/figures/tuning.png)

### Positivity index: the ring measurement is the bottleneck

![Positivity](results/figures/positivity.png)

All hematoxylin-based methods measure the PI to within about 5–6 points on average. **With perfect, ground-truth masks the error is larger: 9.1 points** (8.0–10.4), and it grows with crowding:

| Nuclei per tile | 10 | 25 | 45 | 70 | 100 |
|---|---|---|---|---|---|
| PI error with perfect masks (pp) | 1.7 | 5.3 | 7.6 | 13.5 | 17.6 |

Of the 1,022 misclassified nuclei on perfect masks, **985 are false positives**. In a crowded nest, the 6 px ring around a negative nucleus picks up its positive neighbour's brown membrane. Most likely, the segmentation methods miss many of exactly those crowded nuclei, which happens to lower their PI error.

So the PI agreement in the main table is partly a cancellation of errors, not evidence of a good positivity measurement. A cell-level boundary, for example a watershed on the DAB membranes, would be the next step.

### Real tissue

![Real IHC image](results/figures/real_ihc.png)

On `skimage.data.immunohistochemistry()` the pipeline outlines **314 nuclei**, 184 of them DAB-positive (PI 58.6%). There are no annotations for this image, so these numbers are **illustrative only**.

In the stroma the outlines match individual nuclei well. Inside the tumour nests the nuclei are pale, elongated and packed tightly, and the method merges groups of them into large regions: the 99th-percentile region is 1,651 px against a median of 136 px. **The count is therefore an undercount and the PI should not be trusted.** This is the domain gap between the synthetic nests, which are rounder, less crowded and cleaner, and real tissue. The next section measures that gap on expert-annotated tissue.

## Real-data validation: NuInsSeg

[NuInsSeg](https://www.kaggle.com/datasets/ipateam/nuinsseg) (Mahbod et al., *Scientific Data*, 2024) has 665 H&E image patches (512 × 512 px) from 31 human and mouse organs, with **30,698 nuclei outlined by experts**. It also marks "vague" regions where even the annotators were unsure. The data is not included in this repository: download it from Kaggle and pass the extracted folder to the CLI.

H&E is not IHC, but the nuclei in both are stained with hematoxylin. So the dataset tests the segmentation half of the pipeline on real tissue. It cannot test DAB positivity.

### Protocol

- **Split by organ, not by image.** 11 organs (236 images) are used for tuning and 20 other organs (429 images, 15,484 nuclei) for testing. The test numbers therefore show how the methods do on organs they have never seen.
- **Two parameter settings per method.** *Synthetic-tuned* uses the parameters from the synthetic benchmark unchanged. *Re-tuned* searches four knobs on the tuning organs only: image scale, a multiplier on the Otsu threshold, the absolute hematoxylin floor and the watershed peak distance. The method code is the same.
- **Vague regions are left out.** Expert and predicted nuclei that lie mostly in a vague region are removed, and Dice is computed outside those regions.
- Panoptic Quality and object F1 use the same IoU > 0.5 matching as before. The 95% CIs are bootstrapped over test images.

### Results on the 20 unseen organs

![Synthetic-tuned vs re-tuned PQ on real tissue](results/nuinsseg/figures/real_overall.png)

| Method | Parameters | Dice | Object F1 | Panoptic Quality | Found / expert nuclei |
|---|---|---|---|---|---|
| HED + adaptive | re-tuned | 0.606 (0.585–0.626) | **0.395** (0.374–0.415) | **0.272** (0.257–0.287) | 0.90 |
| **HED + Otsu + watershed** | re-tuned | **0.609** (0.588–0.630) | 0.387 (0.366–0.407) | 0.267 (0.251–0.282) | **1.04** |
| HED + Otsu | re-tuned | 0.593 (0.574–0.612) | 0.339 (0.322–0.356) | 0.231 (0.218–0.244) | 0.69 |
| Grayscale + Otsu | re-tuned | 0.405 (0.381–0.428) | 0.131 (0.117–0.146) | 0.093 (0.083–0.103) | 0.37 |
| HED + Otsu + watershed | synthetic-tuned | 0.594 (0.571–0.616) | 0.235 (0.218–0.253) | 0.163 (0.151–0.176) | 5.82 |
| HED + Otsu | synthetic-tuned | 0.590 (0.567–0.613) | 0.223 (0.205–0.241) | 0.156 (0.143–0.170) | 3.05 |
| HED + adaptive | synthetic-tuned | 0.529 (0.508–0.549) | 0.194 (0.176–0.213) | 0.128 (0.116–0.142) | 5.69 |
| Grayscale + Otsu | synthetic-tuned | 0.405 (0.381–0.429) | 0.119 (0.106–0.133) | 0.085 (0.075–0.095) | 0.58 |

*Found / expert nuclei* is the total number of predicted nuclei divided by the total number of expert nuclei. Per-image relative count errors are not averaged here, because a few images with 2–5 nuclei produce errors of several thousand percent and swamp the mean.

**1. The synthetic parameters do not transfer.** The best synthetic PQ was 0.654. On real tissue the same watershed pipeline reaches 0.163 and finds 5.8 nuclei for every expert nucleus. Two measurable differences are behind the failure (medians over the tuning organs):

| | Synthetic tiles | NuInsSeg |
|---|---|---|
| Nucleus area | 150 px | 685 px |
| Hematoxylin OD, background | 0.009 | 0.051 |
| Hematoxylin OD, nuclei | 0.038 | 0.082 |

Real nuclei are about 2× larger across, so the clean-up and the watershed peak distance are tuned for the wrong size and nuclei break into fragments. In H&E, eosin also leaks into the hematoxylin channel. Background therefore reads 0.051, twice the synthetic floor of 0.026, and the floor never applies.

**2. Re-tuning helps a lot, but the gap stays.** The tuning picked scale 2.0 (images halved, so nuclei match the synthetic size), a floor of 0.055 and a peak distance of 5. Watershed PQ rises from 0.163 to 0.267, and the count goes from 5.8× to 1.04× the expert count. PQ is still well under half of the synthetic value.

**3. Deconvolution still matters most. Watershed no longer wins.** Grayscale + Otsu stays far behind (PQ 0.09), as on the synthetic tiles. Watershed and the adaptive threshold now tie (their CIs overlap), and both beat plain Otsu. A likely reason: real nuclei have textured chromatin and irregular shapes, so the distance transform can have several peaks inside one nucleus and watershed splits it. That would cancel much of what it gains on touching nuclei.

![Per-organ PQ](results/nuinsseg/figures/real_by_organ.png)

**4. Quality depends strongly on the organ:** PQ runs from 0.06 (human brain) to 0.42 (human pancreas). The examples below are the best, median and worst test images with at least 15 expert nuclei.

![Best, median and worst test image](results/nuinsseg/figures/real_examples.jpg)

**5. One global threshold cannot fit every organ.** The first real-data run kept the synthetic floor of 0.026. In mouse fat, where most of the image is empty adipocytes, Otsu then separated background from eosin instead of nuclei from the rest, and the pipeline found, for example, 145 "nuclei" in an image with 5. So the floor was added to the tuning grid. Moving it to 0.055 changes the watershed results on the test organs like this:

| Watershed, re-tuned | Floor 0.026 (synthetic) | Floor 0.055 (tuned on real tissue) |
|---|---|---|
| PQ, all test organs | 0.274 | 0.267 |
| Found / expert nuclei | 1.71 | 1.04 |
| Median per-image count error | +26% | 0% |
| PQ, mouse fat (42 images) | 0.02 | 0.16 |
| PQ, human liver (40 images) | 0.33 | 0.16 |

The higher floor fixes the fat images and makes counts far more reliable. It costs organs with pale nuclei, such as liver, whose nuclei now fall under the floor. Overall PQ barely moves. A fixed threshold trades one organ against another. Per-slide stain normalisation, or a learned segmenter, would be needed to do better on both.

**Caveat.** The floor value was chosen on the tuning organs only. The decision to tune it at all, however, came from seeing the first test run. The test numbers above are therefore slightly optimistic.

## Real-data validation: BCData (Ki-67)

NuInsSeg cannot test the positivity half of the pipeline. [BCData](https://sites.google.com/view/bcdataset) (Huang et al., MICCAI 2020) can: it has 1,338 Ki-67-stained breast-cancer images (640 × 640 px, 40×, 0.2239 µm/px), and experts marked every tumour cell as **positive or negative**. The dataset is for non-commercial research only and is not included in this repository.

**Ki-67 is not the marker the synthetic tiles model.** In the synthetic tiles, DAB sits in a ring around a blue nucleus, as with membrane markers such as HER2. Ki-67 stains the nucleus itself, so a positive cell has a brown nucleus instead of a blue one. Two design choices are therefore compared:

- **Detection channel:** hematoxylin only (*H*), or hematoxylin + DAB (*H+DAB*), so brown nuclei count as nuclei too.
- **Positivity feature:** mean DAB in a 6 px *ring* around the nucleus (the synthetic design), or mean DAB *inside* the nucleus.

### Protocol

- **Tuning:** 200 randomly chosen training images (seeded). Per detector, the search covers scale, threshold mode and floor, and the watershed peak distance, and picks the highest detection F1. The positive/negative DAB threshold is then set to the highest balanced accuracy on the matched training cells.
- **Test:** all 402 test images, with 65,432 expert-marked cells. The validation split is not used.
- **Matching:** BCData has one point per cell, so each detected nucleus is reduced to its centroid. Centroids are matched one-to-one to expert points within 15 px (3.4 µm). That is under half the median distance between neighbouring expert points (32 px).
- **Metrics:** detection F1, F1 per class (a detected cell counts only if its class is right too), classification accuracy on matched cells, and the per-image Ki-67 index error in percentage points (pp). The 95% CIs are bootstrapped over test images.

### Results on the 402 test images

![Detection F1 and Ki-67 index error](results/bcdata/figures/ki67_summary.png)

| Pipeline | Detection F1 | Positive F1 | Negative F1 | Class accuracy | \|Index error\| (pp) | Index bias (pp) | r |
|---|---|---|---|---|---|---|---|
| As built (synthetic parameters, H + watershed, ring) | 0.207 (0.192–0.222) | 0.350 | 0.028 | 95.4% | 62.1 (60.1–64.2) | +62.1 | 0.23 |
| Re-tuned, H, ring DAB | 0.625 (0.617–0.633) | 0.516 | 0.559 | 89.3% | **7.0** (6.4–7.6) | −0.9 | 0.91 |
| Re-tuned, H, nuclear DAB | 0.625 (0.617–0.633) | 0.600 | **0.588** | **95.7%** | 8.2 (7.5–8.9) | −5.0 | 0.90 |
| Re-tuned, H+DAB, ring DAB | **0.665** (0.656–0.674) | 0.673 | 0.502 | 86.7% | 8.4 (7.6–9.2) | +1.4 | 0.88 |
| **Re-tuned, H+DAB, nuclear DAB** | **0.665** (0.656–0.674) | **0.779** | 0.546 | **95.7%** | 8.2 (7.4–9.1) | +4.9 | 0.88 |

The re-tuned rows use the adaptive threshold. It had the best detection F1 on the tuning images, both on the H channel (0.556) and on H+DAB (0.572). *r* is the Pearson correlation between the expert and pipeline index across images.

![Expert vs pipeline Ki-67 index per image](results/bcdata/figures/ki67_index_scatter.png)

**1. As built, the pipeline reports almost every image as ~100% positive.** It finds 17% of the cells, nearly all of them brown, and overstates the index by 62 pp. The cause is Otsu's threshold, not the methods. The darkest brown nuclei are almost black (mean RGB about 9, 10, 14), and colour deconvolution reads them as very high hematoxylin. Otsu separates this ~1% of pixels from everything else (70% of them lie within 15 px of a positive cell). Its cut lands at a median of 0.45 OD, while negative nuclei sit at 0.055 and background at 0.021 (smoothed hematoxylin channel, 40 training images). Every negative cell falls below the cut.

**2. A fixed threshold fixes detection.** The tuning grid allows a fixed optical-density threshold in place of Otsu. All six hematoxylin-based detectors chose it. On the tuning images, H + adaptive reaches F1 0.21 with plain Otsu, 0.35 with Otsu at a quarter of its value, and 0.556 with the best fixed threshold. On the test images, detection F1 triples, from 0.21 to 0.63–0.67.

**3. Nuclear DAB is the right feature for a nuclear marker.** Among matched cells, DAB inside the nucleus separates positive from negative cells with AUC 0.99, against 0.93 for the ring. Classification accuracy rises from 86.7% to 95.7%.

![Ring vs nuclear DAB for expert-positive and expert-negative cells](results/bcdata/figures/ki67_dab_features.png)

**4. Better classification barely moves the index error, because detection now dominates it.** With H+DAB and nuclear DAB, the pipeline reports 94% as many positive cells as the experts but only 78% as many negative ones, so the index is biased by +4.9 pp. With H alone the bias flips to −5.0 pp, because H misses brown nuclei and reports only 72% as many positive cells. The lowest error, 7.0 pp for H with ring DAB, comes from errors cancelling: its classification accuracy (89%) is well below the 96% of nuclear DAB. This is the same pattern as the positivity index on the synthetic tiles.

**5. Pale negative nuclei are the main failure.** The examples below show a low-index (15th percentile), a median and a high-index (90th percentile) test image. In the low-index image the faint grey-blue negative nuclei are missed, and the index comes out at 59% instead of 13%. Precision is also capped: BCData marks only tumour cells, so detected stromal and immune nuclei count as false positives. A classical pipeline has no way to tell them apart.

![Expert points and pipeline detections, orange = positive, blue = negative](results/bcdata/figures/ki67_examples.jpg)

**Caveat.** The fixed-threshold option was added after a first BCData run, which used only Otsu-based thresholds, gave the failure described in point 1. The cause was then measured on training images, and every value was chosen on training images. Still, the decision to add the option came from a test result, so the test numbers are slightly optimistic.

## Limitations

- **Synthetic tiles are simpler than tissue.** There are no real cell shapes, no section artefacts, no stain batch variation and no out-of-focus regions. On NuInsSeg, PQ falls from 0.654 to 0.267 even after re-tuning.
- **Real-data checks cover one IHC marker.** NuInsSeg (H&E) tests segmentation only. BCData tests Ki-67, a nuclear marker. Membrane markers such as HER2, the case the ring feature was designed for, have no real-data check here.
- **No tumour/non-tumour distinction.** A Ki-67 index should count tumour cells only. The pipeline counts every nucleus it finds, so stromal and immune cells dilute the index.
- **One stain matrix.** The default H-DAB vectors are used for both generation and deconvolution. Real slides need stain vectors estimated per scanner and lab (e.g. the Macenko or Vahadane methods).
- **Classical methods only.** Learned instance segmenters (StarDist, Cellpose, HoVer-Net) trained on annotated data such as MoNuSeg or PanNuke would be the natural next comparison. They need annotated training data or pretrained weights and are left as the next step.
- **The ring positivity rule** (a fixed 6 px ring, one threshold) breaks down in crowded nests and does not suit nuclear markers. For Ki-67, DAB inside the nucleus works much better (see BCData).
- **Not a medical device.** This is an educational and research project only.

## How to run

```bash
git clone https://github.com/bahargoktas/ihc-nuclei-segmentation.git
cd ihc-nuclei-segmentation
pip install -r requirements.txt

python -m ihcseg benchmark                              # tune + 150 test tiles + figures, ~40 s
python -m ihcseg segment my_tile.png --out overlay.png --csv nuclei.csv
python -m ihcseg segment --demo --out overlay.png       # scikit-image's IHC sample
python -m ihcseg nuinsseg --data path/to/NuInsSeg       # real-tissue validation, ~15 min on 2 cores
python -m ihcseg ki67 --data path/to/BCData             # Ki-67 validation, ~25 min on 2 cores
pytest -q                                               # 20 tests
```

`segment` reads the tuned parameters from `results/metrics.json`, falling back to the same values built in, and writes a per-nucleus table: centroid, area, ring DAB density and positive flag. `benchmark` writes `metrics.json` and `records.csv` (one row per tile and method) and the figures. Everything is seeded.

`nuinsseg` expects the Kaggle folder layout (one folder per organ with `tissue images/`, `label masks modify/` and `vague areas/mask binary/`). It writes `results/nuinsseg/metrics.json`, `records.csv` (one row per test image, setting and method), `tuning_sweep.csv` (mean PQ and F1 for every grid point) and the figures. The organ split is seeded.

`ki67` expects BCData's layout (`images/{train,test}/N.png`, `annotations/{split}/{positive,negative}/N.h5`). It writes `results/bcdata/metrics.json` (tuned parameters and every detector × feature result), `records.csv` (one row per test image, setting, detector and feature), `tuning_sweep.csv` and `test_cells.csv.gz` (DAB features of matched test cells), plus the figures.

The tests run both real-data commands on small fake datasets with the same layouts, so CI does not need the real data.

## Project structure

```
ihc-nuclei-segmentation/
├── ihcseg/
│   ├── synth.py       # Beer-Lambert synthetic IHC tiles with exact instance masks
│   ├── segment.py     # deconvolution, Otsu / adaptive / watershed, ring-DAB positivity
│   ├── metrics.py     # Dice, IoU matching, object F1, Panoptic Quality, PI, bootstrap CIs
│   ├── benchmark.py   # tuning set, fresh test set, density stress test
│   ├── real.py        # NuInsSeg loader, organ-level split, re-tuning and evaluation
│   ├── ki67.py        # BCData loader, point matching, detection channels, Ki-67 index evaluation
│   ├── plots.py       # README figures and real-image overlay
│   └── __main__.py    # CLI: benchmark | segment | nuinsseg | ki67
├── tests/             # unit tests; real-data tests use a generated fake dataset
├── results/           # synthetic benchmark; results/nuinsseg/ and results/bcdata/ hold the real-data runs
└── requirements.txt
```

## License

MIT, see [LICENSE](LICENSE).
