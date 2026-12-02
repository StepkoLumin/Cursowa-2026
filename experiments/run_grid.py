"""Аналіз чутливості до розміру сітки: той самий k-NN (k=3), різні сітки (колонки × рядки).

Основна сітка 8×6 зафіксована заздалегідь; решта - лише аналіз чутливості (показуємо ВСІ рядки,
не вибираємо найкращий за тестом). Для кожної сітки пороги калібруються заново.
Тест (92 знімки) дає precision/recall/F1/хибні тривоги; валідація (лише дефекти, десктоп) - додатковий recall.
Запуск з кореня проєкту:   python experiments/run_grid.py
"""
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest.evaluation import binary_metrics               # noqa: E402
from vtest.features import image_features                # noqa: E402
from vtest.knn import ReferenceModel                     # noqa: E402
from vtest.preprocess import normalize                   # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")
GRIDS = [(4, 3), (8, 6), (8, 10), (10, 8), (12, 9), (16, 12)]      # (колонки, рядки)
PRIMARY = (8, 6)
K, FLOOR = 3, 0.01
TYPES = ["missing", "color", "shifted", "font_size", "overlap", "text_overflow"]


def load(p):
    return normalize(cv2.imread(str(p)))


def read_labels(split):
    p = DATA / split / "labels.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def name(g):
    return f"{g[0]}×{g[1]}"


def main():
    test_labels, val_labels = read_labels("test"), read_labels("validation")
    
    if not test_labels:
        print(f"ПОМИЛКА: Не знайдено файлу labels.csv або даних за шляхом: {DATA / 'test'}")
        print("Перевірте, чи правильно налаштована папка data у корені проєкту.")
        return

    configs = sorted({r["config"] for r in test_labels})
    res = {"test": defaultdict(list), "validation": defaultdict(list)}

    for cfg in configs:
        print(f"== {cfg}: завантаження зображень")
        base = [load(p) for p in sorted((DATA / "baselines" / cfg).glob("*.png"))]
        cal = [load(p) for p in sorted((DATA / "calibration" / cfg).glob("*.png"))]
        sets = {
            "test": [(r, load(DATA / "test" / r["file"])) for r in test_labels if r["config"] == cfg],
            "validation": [(r, load(DATA / "validation" / r["file"])) for r in val_labels if r["config"] == cfg]
        }
        for g in GRIDS:
            model = ReferenceModel(k=K, floor_rel=FLOOR).fit([image_features(i, g) for i in base])
            model.calibrate_tau([image_features(i, g) for i in cal])
            for split, items in sets.items():
                for r, img in items:
                    t0 = time.perf_counter()
                    pred = model.predict(image_features(img, g))[0]
                    ms = (time.perf_counter() - t0) * 1000
                    res[split][g].append({"label": r["label"], "type": r["defect_type"], "pred": pred, "ms": ms})
            print(f"   сітка {name(g)} готова")

    def metr(rows):
        return binary_metrics([r["label"] == "defect" for r in rows], [r["pred"] for r in rows])

    print("\nТЕСТ (усі конфігурації разом)")
    print(f"{'сітка':>7} {'комірок':>8} | {'precision':>9} {'recall':>7} {'F1':>6} {'FP':>4} {'FN':>4} | {'мс/знімок':>9}")
    for g in GRIDS:
        rows = res["test"][g]
        if not rows:
            continue
        m = metr(rows)
        mark = " *" if g == PRIMARY else ""
        avg_ms = sum(r['ms'] for r in rows) / len(rows)
        print(f"{name(g):>7} {g[0] * g[1]:>8} | {m['precision']:9.3f} {m['recall']:7.3f} {m['f1']:6.3f} "
              f"{m['fp']:4d} {m['fn']:4d} | {avg_ms:9.0f}{mark}")
    print("(* = основна сітка, зафіксована заздалегідь)")

    print("\nRecall за типами дефектів на тесті (знайдено / усього)")
    print(f"{'сітка':>7} " + " ".join(f"{t:>13s}" for t in TYPES))
    for g in GRIDS:
        cells = []
        for t in TYPES:
            sub = [r for r in res["test"][g] if r["label"] == "defect" and r["type"] == t]
            cells.append(f"{sum(r['pred'] for r in sub)}/{len(sub)}")
        print(f"{name(g):>7} " + " ".join(f"{c:>13s}" for c in cells))

    if val_labels:
        print("\nВАЛІДАЦІЯ (лише дефекти, десктоп): recall")
        for g in GRIDS:
            rows = res["validation"][g]
            if rows:
                print(f"{name(g):>7}  {sum(r['pred'] for r in rows)}/{len(rows)}"
                      f" = {sum(r['pred'] for r in rows) / len(rows):.3f}")

    out = DATA / "results"
    out.mkdir(parents=True, exist_ok=True)
    flat = []
    with open(out / "grid_results.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["cols", "rows", "split", "n", "precision", "recall", "f1", "fp", "fn", "ms_per_image"])
        for split in ("test", "validation"):
            for g in GRIDS:
                rows = res[split][g]
                if not rows:
                    continue
                m = metr(rows)
                ms = sum(r["ms"] for r in rows) / len(rows)
                wr.writerow([g[0], g[1], split, len(rows), round(m["precision"], 4), round(m["recall"], 4),
                             round(m["f1"], 4), m["fp"], m["fn"], round(ms, 1)])
                flat.append((split, g, m, ms))
    print(f"\nЗбережено: {out / 'grid_results.csv'}")

    try:                        # графік, якщо встановлено matplotlib
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        labels = [name(g) for g in GRIDS]
        x = np.arange(len(GRIDS))
        test_m = {g: metr(res["test"][g]) if res["test"][g] else {"f1": 0, "recall": 0, "precision": 0, "fp": 0, "fn": 0} for g in GRIDS}
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
        w = 0.27
        series = [("F1 (тест)", [test_m[g]["f1"] for g in GRIDS], "#d79b00"),
                  ("Recall (тест)", [test_m[g]["recall"] for g in GRIDS], "#6c8ebf")]
        if val_labels:
            series.append(("Recall (валідація)", [
                sum(r["pred"] for r in res["validation"][g]) / max(len(res["validation"][g]), 1) for g in GRIDS],
                "#82b366"))
        for i, (lab, vals, col) in enumerate(series):
            bars = ax1.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=lab, color=col)
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylim(0, 1.15)
        ax1.set_xlabel("Сітка (колонки × рядки)")
        ax1.set_title("Якість залежно від сітки", pad=30)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series), frameon=False, fontsize=9)
        ax1.grid(alpha=0.25)
        bars = ax2.bar(x, [test_m[g]["fp"] for g in GRIDS], color="#c0504d")
        for b, g in zip(bars, GRIDS):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, str(test_m[g]["fp"]), ha="center")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_xlabel("Сітка (колонки × рядки)")
        ax2.set_ylabel("Хибні тривоги на тесті (з 56 нормальних)")
        ax2.set_title("Хибні тривоги залежно від сітки", pad=30)
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        (out / "charts").mkdir(exist_ok=True)
        fig.savefig(out / "charts" / "06_grid_sensitivity.png", dpi=200)
        print(f"Графік: {out / 'charts' / '06_grid_sensitivity.png'}")
    except ImportError:
        print("matplotlib не встановлено: графік пропущено (pip install matplotlib)")


if __name__ == "__main__":
    main()