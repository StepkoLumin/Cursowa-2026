"""Експеримент, підхід A: піксельна різниця. Запуск з кореня: python experiments/run_pixel.py"""
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest.pixel_diff import build_references, closest_reference, calibrate_threshold   # noqa: E402
from vtest.preprocess import normalize                                           # noqa: E402
from vtest.evaluation import print_report                                        # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")


def load(path: Path):
    return normalize(cv2.imread(str(path)))


def main():
    with open(DATA / "test" / "labels.csv", encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))
    configs = sorted({r["config"] for r in labels})
    all_rows = []

    for cfg in configs:
        baselines = [load(p) for p in sorted((DATA / "baselines" / cfg).glob("*.png"))]
        cal_files = sorted((DATA / "calibration" / cfg).glob("*.png"))
        if not cal_files:
            print(f"[{cfg}] немає калібрувального набору. Запустіть scripts/generate_calibration.py")
            continue
        refs = build_references(baselines, cfg)
        cal_scores = [closest_reference(load(p), refs)[1] for p in cal_files]
        thr = calibrate_threshold(cal_scores)
        print(f"\n[{cfg}] еталонів={len(baselines)}, калібрувальних={len(cal_files)}, "
              f"оцінки калібрування: min={min(cal_scores):.5f} max={max(cal_scores):.5f}, поріг={thr:.5f}")

        rows = []
        for r in labels:
            if r["config"] != cfg:
                continue
            img = load(DATA / "test" / r["file"])
            t0 = time.perf_counter()
            _, score, _ = closest_reference(img, refs)
            dt = (time.perf_counter() - t0) * 1000
            rows.append({**r, "score": score, "threshold": thr, "predicted": score > thr, "time_ms": dt})
        print_report(f"Піксельна різниця, {cfg}", rows)
        all_rows += rows

    print_report("Піксельна різниця, УСІ конфігурації", all_rows)

    out = DATA / "results"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["file", "config", "label", "defect_type", "mutation", "score", "threshold", "predicted", "time_ms"]
    with open(out / "pixel_results.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(all_rows)
    print(f"\nРезультати збережено: {out / 'pixel_results.csv'}")


if __name__ == "__main__":
    main()