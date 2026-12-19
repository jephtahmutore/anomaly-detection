"""Run all detectors on the labelled datasets and report the results.

    python main.py                       # both datasets, all three detectors
    python main.py --datasets network --models isolation_forest
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src import plots
from src.anomaly_detectors import DETECTORS
from src.data_loader import DATASETS, load_split
from src.evaluation import evaluate


def run(datasets, models, figures_dir: Path | None, seed: int = 42, clean_train: bool = False) -> dict:
    results = {}
    suffix = "_clean" if clean_train else ""
    for name in datasets:
        split = load_split(name, seed=seed)
        contamination = split.contamination
        flag_rate = contamination  # share of training rows each detector treats as outliers
        if clean_train:
            # Semi supervised setting: fit on known good rows only. The alarm
            # threshold then sits at the 99th percentile of normal scores.
            split.X_train = split.X_train[split.y_train == 0]
            split.y_train = split.y_train[split.y_train == 0]
            flag_rate = 0.01
        print(f"\n{name}: {len(split.X_train)} train / {len(split.X_test)} test rows, "
              f"{len(split.features)} features, {contamination:.1%} anomalies"
              f"{', trained on normal rows only' if clean_train else ''}")
        detections, results[name] = [], {}
        for key in models:
            start = time.perf_counter()
            det = DETECTORS[key](split.X_train, split.X_test, flag_rate, seed=seed)
            metrics = evaluate(split.y_test, det.predictions, det.scores)
            metrics["seconds"] = round(time.perf_counter() - start, 2)
            results[name][det.name] = metrics
            detections.append(det)
            print(f"  {det.name:<18} precision {metrics['precision']:.3f}  recall {metrics['recall']:.3f}  "
                  f"F1 {metrics['f1']:.3f}  ROC AUC {metrics['roc_auc']:.3f}  ({metrics['seconds']}s)")
        if figures_dir:
            plots.roc_curves(split.y_test, detections, f"ROC curves, {name} dataset", figures_dir / f"roc_{name}{suffix}.png")
            plots.score_distributions(split.y_test, detections, f"Anomaly scores on the {name} test split",
                                      figures_dir / f"scores_{name}{suffix}.png")
    if figures_dir:
        plots.metric_bars(results, figures_dir / f"metrics{suffix}.png")
    return results


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=list(DATASETS))
    p.add_argument("--models", nargs="+", choices=list(DETECTORS), default=list(DETECTORS))
    p.add_argument("--figures", type=Path, default=Path("docs/figures"), help="where to save charts")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--json", type=Path, help="also write the metrics to this file")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--clean-train", action="store_true",
                   help="fit on the normal training rows only (semi supervised setting)")
    args = p.parse_args(argv)

    figures = None if args.no_figures else args.figures
    if figures:
        figures.mkdir(parents=True, exist_ok=True)
    results = run(args.datasets, args.models, figures, args.seed, args.clean_train)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
