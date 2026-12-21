# IHC Nuclei Segmentation

Classical nucleus segmentation and DAB positivity scoring for immunohistochemistry (IHC) images. The methods are **benchmarked on synthetic tiles with exact nucleus masks**, **stress-tested against crowding**, and then **validated on 665 expert-annotated real tissue images from 31 organs** (NuInsSeg), with tuning and testing on different organs.

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![scikit-image](https://img.shields.io/badge/scikit--image-0.22%2B-orange) ![tests](https://img.shields.io/badge/tests-pytest-green)

## Why this project

Counting nuclei and the share of stained (DAB-positive) cells is everyday work in digital pathology. It is the basis of the Ki-67 index and of hormone-receptor and HER2 scoring. Classical pipelines (colour deconvolution, thresholding, watershed) are still widely used, but they are rarely **measured**: real slides almost never come with a mask for every nucleus.

So this project builds tiles where the truth is known exactly. It then asks four questions:

1. How much does colour deconvolution matter?
2. How much does watershed splitting help?
3. How does each method degrade as nuclei crowd together?
4. Is the positivity index trustworthy?

A fifth question checks the whole approach: **do the synthetic results carry over to real, expert-annotated tissue?** The answer is mostly no, and the [real-data section](#real-data-validation-nuinsseg) measures by how much and why.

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

## Limitations

- **Synthetic tiles are simpler than tissue.** There are no real cell shapes, no section artefacts, no stain batch variation and no out-of-focus regions. On NuInsSeg, PQ falls from 0.654 to 0.267 even after re-tuning.
- **The real-data check is H&E, not IHC.** It validates nucleus segmentation only. DAB positivity still has no real ground truth here; a Ki-67 dataset with positive/negative labels (e.g. BCData) would be the next step.
- **One stain matrix.** The default H-DAB vectors are used for both generation and deconvolution. Real slides need stain vectors estimated per scanner and lab (e.g. the Macenko or Vahadane methods).
- **Classical methods only.** Learned instance segmenters (StarDist, Cellpose, HoVer-Net) trained on annotated data such as MoNuSeg or PanNuke would be the natural next comparison. They need annotated training data or pretrained weights and are left as the next step.
- **The positivity rule is a fixed 6 px ring** with one threshold. As shown above, it breaks down in crowded nests.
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
pytest -q                                               # 14 tests
```

`segment` reads the tuned parameters from `results/metrics.json`, falling back to the same values built in, and writes a per-nucleus table: centroid, area, ring DAB density and positive flag. `benchmark` writes `metrics.json` and `records.csv` (one row per tile and method) and the figures. Everything is seeded.

`nuinsseg` expects the Kaggle folder layout (one folder per organ with `tissue images/`, `label masks modify/` and `vague areas/mask binary/`). It writes `results/nuinsseg/metrics.json`, `records.csv` (one row per test image, setting and method), `tuning_sweep.csv` (mean PQ and F1 for every grid point) and the figures. The organ split is seeded. The tests run this command on a small fake dataset with the same layout, so CI does not need the real data.

## Project structure

```
ihc-nuclei-segmentation/
├── ihcseg/
│   ├── synth.py       # Beer-Lambert synthetic IHC tiles with exact instance masks
│   ├── segment.py     # deconvolution, Otsu / adaptive / watershed, ring-DAB positivity
│   ├── metrics.py     # Dice, IoU matching, object F1, Panoptic Quality, PI, bootstrap CIs
│   ├── benchmark.py   # tuning set, fresh test set, density stress test
│   ├── real.py        # NuInsSeg loader, organ-level split, re-tuning and evaluation
│   ├── plots.py       # README figures and real-image overlay
│   └── __main__.py    # CLI: benchmark | segment | nuinsseg
├── tests/             # unit tests; real-data tests use a generated fake dataset
├── results/           # synthetic benchmark outputs; results/nuinsseg/ holds the real-data run
└── requirements.txt
```

## License

MIT, see [LICENSE](LICENSE).
