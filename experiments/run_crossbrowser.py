"""Кросбраузерний експеримент: еталони одного браузера застосовуємо до знімків іншого.

Для кожного розміру вікна беремо всі пари (браузер еталонів, браузер знімків). Діагональ (той самий
браузер) - нормальний режим; поза діагоналлю показує, що буде, якщо брати чужі еталони.
Піксельний метод (A) і k-NN (B) калібруються за ЕТАЛОНАМИ ТОГО БРАУЗЕРА, чиї еталони використано.
Запуск з кореня проєкту:   python experiments/run_crossbrowser.py
"""
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest.evaluation import binary_metrics                          # noqa: E402
from vtest.features import image_features                            # noqa: E402
from vtest.knn import ReferenceModel                                 # noqa: E402
from vtest.pixel_diff import build_reference, pixel_score, calibrate_threshold   # noqa: E402
from vtest.preprocess import normalize                               # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")
K, FLOOR = 3, 0.01


def load(p):
    return normalize(cv2.imread(str(p)))


def parse(cfg):
    """'catalog/chromium_1366x768' -> ('chromium', '1366x768')"""
    name = cfg.split("/")[-1]
    browser, viewport = name.split("_", 1)
    return browser, viewport


def page_of(cfg):
    return cfg.split("/")[0]


def main():
    with open(DATA / "test" / "labels.csv", encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))
    configs = sorted({r["config"] for r in labels})
    groups = sorted({(page_of(c), parse(c)[1]) for c in configs})

    out_rows = []
    for page, vp in groups:
        group = [c for c in configs if page_of(c) == page and parse(c)[1] == vp]
        if len(group) < 2:
            continue
        # підготовка: моделі кожного браузера
        models = {}
        for cfg in group:
            base_imgs = [load(p) for p in sorted((DATA / "baselines" / cfg).glob("*.png"))]
            cal_imgs = [load(p) for p in sorted((DATA / "calibration" / cfg).glob("*.png"))]
            knn = ReferenceModel(k=K, floor_rel=FLOOR).fit([image_features(i) for i in base_imgs])
            knn.calibrate_tau([image_features(i) for i in cal_imgs])
            ref = build_reference(base_imgs)
            thr = calibrate_threshold([pixel_score(i, ref) for i in cal_imgs])
            models[cfg] = (knn, ref, thr)
        tests = {cfg: [(r, load(DATA / "test" / r["file"])) for r in labels if r["config"] == cfg] for cfg in group}

        print(f"\n=== Сторінка {page}, розмір вікна {vp} ===")
        print(f"{'еталони':>9} {'знімки':>9} {'метод':>6} | {'precision':>9} {'recall':>7} {'F1':>6} "
              f"{'FP':>4} {'FN':>4} {'FPR':>6}")
        for mcfg in group:
            knn, ref, thr = models[mcfg]
            for tcfg in group:
                y_true = [r["label"] == "defect" for r, _ in tests[tcfg]]
                pred_a = [pixel_score(img, ref) > thr for _, img in tests[tcfg]]
                pred_b = [knn.predict(image_features(img))[0] for _, img in tests[tcfg]]
                for name, pred in (("A", pred_a), ("B", pred_b)):
                    m = binary_metrics(y_true, pred)
                    same = "(свої)" if mcfg == tcfg else ""
                    print(f"{parse(mcfg)[0]:>9} {parse(tcfg)[0]:>9} {name:>6} | {m['precision']:9.3f} "
                          f"{m['recall']:7.3f} {m['f1']:6.3f} {m['fp']:4d} {m['fn']:4d} {m['fpr']:6.3f}  {same}")
                    out_rows.append([page, vp, parse(mcfg)[0], parse(tcfg)[0], name, m["precision"], m["recall"],
                                     m["f1"], m["fp"], m["fn"], m["fpr"]])
        print("FPR = частка нормальних знімків, помилково позначених як дефект.")

    out = DATA / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "crossbrowser.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["page", "viewport", "baselines_from", "images_from", "method", "precision", "recall", "f1",
                     "fp", "fn", "fpr"])
        wr.writerows(out_rows)
    print(f"\nЗбережено: {out / 'crossbrowser.csv'}")


if __name__ == "__main__":
    main()