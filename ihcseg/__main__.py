"""Command-line entry point.

    python -m ihcseg benchmark --per-density 30 --out results
    python -m ihcseg segment tissue.png --out overlay.png --csv nuclei.csv
    python -m ihcseg segment --demo --out overlay.png        # scikit-image's IHC sample
    python -m ihcseg nuinsseg --data /path/to/NuInsSeg       # real-tissue validation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_PARAMS = {"min_od": 0.026, "adaptive": {"block": 31, "floor": 1.0}, "watershed_min_distance": 5,
                  "positivity_threshold": 0.0292}


def cmd_benchmark(args) -> int:
    from skimage import data

    from . import plots
    from .benchmark import _tuning_tiles, evaluate, save, summarize, tune

    params = tune(_tuning_tiles(args.tune_tiles))
    df = evaluate(params, args.per_density)
    summary = summarize(df, params)
    fig = args.out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    if not args.no_figures:
        plots.plot_method_comparison(summary, fig / "method_comparison.png")
        plots.plot_density(summary, fig / "density_stress.png")
        plots.plot_examples(params, fig / "examples.png")
        plots.plot_tuning(params, fig / "tuning.png")
        plots.plot_positivity(df, summary, fig / "positivity.png")
        summary["real_image"] = plots.plot_real(data.immunohistochemistry(), params, fig / "real_ihc.png")
    save(df, summary, args.out)
    print(f"{'method':<26}{'Dice':>7}{'F1':>7}{'PQ':>7}{'count err':>11}{'PI err (pp)':>13}")
    for m, s in summary["overall"].items():
        print(f"{s['label']:<26}{s['dice']['mean']:>7.3f}{s['f1']['mean']:>7.3f}{s['pq']['mean']:>7.3f}"
              f"{100 * s['count_error_rel']['mean']:>10.1f}%{s['pi_abs_error_pp']['mean']:>13.1f}")
    print(f"Saved metrics and figures to {args.out}/")
    return 0


def cmd_segment(args) -> int:
    import csv

    import numpy as np
    from skimage import data
    from skimage.io import imread
    from skimage.measure import regionprops

    from . import plots
    from .segment import ring_dab

    params = DEFAULT_PARAMS
    if args.params and args.params.exists():
        params = json.loads(args.params.read_text())["tuned_params"]
    if args.demo:
        rgb = data.immunohistochemistry()
    elif args.image:
        rgb = imread(args.image)[..., :3]
    else:
        print("Give an image path or --demo", file=sys.stderr)
        return 1
    stats = plots.plot_real(rgb, params, args.out)
    print(json.dumps(stats, indent=2))
    if args.csv:
        pred, _, _ = plots.analyse_real(rgb, params)
        ring = ring_dab(rgb, pred)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "y", "x", "area_px", "ring_dab_od", "positive"])
            for r in regionprops(pred):
                w.writerow([r.label, round(r.centroid[0], 1), round(r.centroid[1], 1), int(r.area),
                            round(ring[r.label], 4), bool(ring[r.label] > params["positivity_threshold"])])
    return 0


def cmd_nuinsseg(args) -> int:
    from . import plots, real

    synthetic = json.loads(args.params.read_text())
    syn_params = synthetic["tuned_params"]
    df, summary = real.run(args.data, syn_params, args.out, jobs=args.jobs)
    fig = args.out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    syn_pq = synthetic["overall"]["hed_watershed"]["pq"]["mean"]
    plots.plot_real_overall(summary, syn_pq, fig / "real_overall.png")
    plots.plot_real_by_organ(summary, fig / "real_by_organ.png")
    plots.plot_real_examples(summary, df, real.list_images(args.data), fig / "real_examples.jpg")
    print(f"{'method':<26}{'setting':<17}{'Dice':>7}{'F1':>7}{'PQ':>7}{'found/expert':>14}")
    for setting, block in summary["overall"].items():
        for m, s in block.items():
            print(f"{s['label']:<26}{setting:<17}{s['dice']['mean']:>7.3f}{s['f1']['mean']:>7.3f}{s['pq']['mean']:>7.3f}"
                  f"{s['count_ratio_pooled']:>14.2f}")
    print(f"Saved real-data metrics and figures to {args.out}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ihcseg", description="Nucleus segmentation and DAB scoring in IHC images")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("benchmark", help="tune, test and stress-test on synthetic tiles with exact masks")
    b.add_argument("--per-density", type=int, default=30, help="test tiles per density level")
    b.add_argument("--tune-tiles", type=int, default=60)
    b.add_argument("--out", type=Path, default=Path("results"))
    b.add_argument("--no-figures", action="store_true")
    b.set_defaults(func=cmd_benchmark)
    s = sub.add_parser("segment", help="segment nuclei and score DAB positivity in a real image")
    s.add_argument("image", type=Path, nargs="?")
    s.add_argument("--demo", action="store_true", help="use scikit-image's IHC sample image")
    s.add_argument("--out", type=Path, default=Path("overlay.png"))
    s.add_argument("--csv", type=Path, help="per-nucleus table")
    s.add_argument("--params", type=Path, default=Path("results/metrics.json"),
                   help="tuned parameters (falls back to built-in defaults)")
    s.set_defaults(func=cmd_segment)
    r = sub.add_parser("nuinsseg", help="validate on real H&E tissue (NuInsSeg, downloaded separately)")
    r.add_argument("--data", type=Path, required=True, help="extracted NuInsSeg folder (one sub-folder per organ)")
    r.add_argument("--out", type=Path, default=Path("results/nuinsseg"))
    r.add_argument("--params", type=Path, default=Path("results/metrics.json"),
                   help="synthetic benchmark output with the synthetic-tuned parameters")
    r.add_argument("--jobs", type=int, default=None)
    r.set_defaults(func=cmd_nuinsseg)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
