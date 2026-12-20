# IHC Nuclei Segmentation

Classical nucleus segmentation and DAB positivity scoring for immunohistochemistry (IHC) images. The methods are **benchmarked on synthetic tiles with exact nucleus masks**, **stress-tested against crowding**, and then applied to a real IHC image.

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![scikit-image](https://img.shields.io/badge/scikit--image-0.22%2B-orange) ![tests](https://img.shields.io/badge/tests-pytest-green)

## Why this project

Counting nuclei and the share of stained (DAB-positive) cells is everyday work in digital pathology. It is the basis of the Ki-67 index and of hormone-receptor and HER2 scoring. Classical pipelines (colour deconvolution, thresholding, watershed) are still widely used, but they are rarely **measured**: real slides almost never come with a mask for every nucleus.

So this project builds tiles where the truth is known exactly. It then asks four questions:

1. How much does colour deconvolution matter?
2. How much does watershed splitting help?
3. How does each method degrade as nuclei crowd together?
4. Is the positivity index trustworthy?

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

In the stroma the outlines match individual nuclei well. Inside the tumour nests the nuclei are pale, elongated and packed tightly, and the method merges groups of them into large regions: the 99th-percentile region is 1,651 px against a median of 136 px. **The count is therefore an undercount and the PI should not be trusted.** This is the domain gap between the synthetic nests, which are rounder, less crowded and cleaner, and real tissue.

## Limitations

- **Synthetic tiles are simpler than tissue.** There are no real cell shapes, no section artefacts, no stain batch variation and no out-of-focus regions. The real-image result shows how much harder dense tumour nests are.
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
pytest -q                                               # 9 tests
```

`segment` reads the tuned parameters from `results/metrics.json`, falling back to the same values built in, and writes a per-nucleus table: centroid, area, ring DAB density and positive flag. `benchmark` writes `metrics.json` and `records.csv` (one row per tile and method) and the figures. Everything is seeded.

## Project structure

```
ihc-nuclei-segmentation/
├── ihcseg/
│   ├── synth.py       # Beer-Lambert synthetic IHC tiles with exact instance masks
│   ├── segment.py     # deconvolution, Otsu / adaptive / watershed, ring-DAB positivity
│   ├── metrics.py     # Dice, IoU matching, object F1, Panoptic Quality, PI, bootstrap CIs
│   ├── benchmark.py   # tuning set, fresh test set, density stress test
│   ├── plots.py       # README figures and real-image overlay
│   └── __main__.py    # CLI: benchmark | segment
├── tests/test_ihcseg.py
├── results/           # metrics, per-tile records and figures from the last run
└── requirements.txt
```

## License

MIT, see [LICENSE](LICENSE).
