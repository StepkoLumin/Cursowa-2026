"""Експеримент, підхід B: k-NN по комірках. Запуск з кореня: python experiments/run_knn.py

Основні параметри зафіксовано ЗАЗДАЛЕГІДЬ: k=3, FLOOR_REL=0.01. Додатково проганяється сітка значень
(аналіз чутливості); у записці наводьте ВСЮ таблицю, а не лише найкращий рядок: вибір найкращого
за тестом дав би завищену оцінку.
"""
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest.config import GRID                              # noqa: E402
from vtest.features import image_features                  # noqa: E402
from vtest.preprocess import normalize                     # noqa: E402
from vtest.knn import ReferenceModel                       # noqa: E402
from vtest.evaluation import print_report, binary_metrics  # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")
KS = [1, 3, 5]
FLOORS = [0.001, 0.01, 0.1]
PRIMARY = (3, 0.01)
SETTINGS = [(k, f) for f in FLOORS for k in KS]


def load(path: Path):
    return normalize(cv2.imread(str(path)))


def cell_rect(idx, w, h, grid=GRID):
    cols, rows = grid
    r, c = divmod(idx, cols)
    return (c * w // cols, r * h // rows, (c + 1) * w // cols, (r + 1) * h // rows)


def overlaps(rect, bbox):
    x0, y0, x1, y1 = rect
    bx, by, bw, bh = bbox
    return not (bx + bw <= x0 or bx >= x1 or by + bh <= y0 or by >= y1)


def main():
    with open(DATA / "test" / "labels.csv", encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))
    configs = sorted({r["config"] for r in labels})
    results = {s: [] for s in SETTINGS}

    for cfg in configs:
        cal_files = sorted((DATA / "calibration" / cfg).glob("*.png"))
        if not cal_files:
            print(f"[{cfg}] немає калібрувального набору. Запустіть scripts/generate_calibration.py")
            continue
        base_feats = [image_features(load(p)) for p in sorted((DATA / "baselines" / cfg).glob("*.png"))]
        cal_feats = [image_features(load(p)) for p in cal_files]

        test = []   # ознаки тесту обчислюємо один раз; час вилучення ознак вимірюємо окремо
        for r in labels:
            if r["config"] != cfg:
                continue
            img = load(DATA / "test" / r["file"])
            t0 = time.perf_counter()
            f = image_features(img)
            test.append((r, f, (time.perf_counter() - t0) * 1000, img.shape[1], img.shape[0]))

        for (k, fl) in SETTINGS:
            model = ReferenceModel(k=k, floor_rel=fl).fit(base_feats)
            model.calibrate_tau(cal_feats)
            for r, f, feat_ms, w, h in test:
                t0 = time.perf_counter()
                pred, scores, ratio = model.predict(f)
                dt = feat_ms + (time.perf_counter() - t0) * 1000    # ознаки + k-NN
                top = int(ratio.argmax())
                localized = ""
                if r["label"] == "defect" and pred and r["w"] != "":
                    bbox = tuple(float(r[x]) for x in ("x", "y", "w", "h"))
                    localized = overlaps(cell_rect(top, w, h), bbox)
                results[(k, fl)].append({**r, "score": float(ratio.max()), "threshold": 1.0,
                                         "predicted": pred, "time_ms": dt,
                                         "top_cell": top, "localized": localized})

    # ---------- аналіз чутливості (УСІ значення) ----------
    print("\nАналіз чутливості (усі конфігурації разом; * = основні параметри, зафіксовані заздалегідь)")
    print(f"{'k':>2} {'floor':>7} | {'precision':>9} {'recall':>7} {'F1':>6} {'FP':>4} {'FN':>4}")
    for (k, fl), rows in results.items():
        if not rows:
            continue
        m = binary_metrics([r["label"] == "defect" for r in rows], [bool(r["predicted"]) for r in rows])
        mark = "*" if (k, fl) == PRIMARY else " "
        print(f"{k:>2} {fl:>7} | {m['precision']:9.3f} {m['recall']:7.3f} {m['f1']:6.3f} "
              f"{m['fp']:4d} {m['fn']:4d} {mark}")

    # ---------- детальний звіт для основних параметрів ----------
    primary = results[PRIMARY]
    for cfg in configs:
        rows = [r for r in primary if r["config"] == cfg]
        if rows:
            print_report(f"k-NN (k={PRIMARY[0]}, floor={PRIMARY[1]}), {cfg}", rows)
    print_report("k-NN, УСІ конфігурації", primary)

    tp = [r for r in primary if r["label"] == "defect" and r["predicted"] and r["localized"] != ""]
    if tp:
        hit = sum(bool(r["localized"]) for r in tp)
        print(f"\nЛокалізація: у {hit}/{len(tp)} виявлених дефектів найвища комірка лежить в області дефекту")

    out = DATA / "results"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["file", "config", "label", "defect_type", "mutation", "score", "threshold",
            "predicted", "time_ms", "top_cell", "localized"]
    with open(out / "knn_results.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(primary)
    print(f"Результати збережено: {out / 'knn_results.csv'}")


if __name__ == "__main__":
    main()