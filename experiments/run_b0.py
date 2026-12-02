"""Чи дає користь саме k-NN? Порівняння B (k-NN) з простішою альтернативою B0.

B0 = «відстань до середнього еталона»: ті самі ознаки, стандартизація й калібрування порогу,
але оцінка комірки - відстань до СЕРЕДНЬОГО еталонного вектора, а не до k-го найближчого.
Запуск з кореня проєкту:   python experiments/run_b0.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest.config import MARGIN, TAU_MIN                  # noqa: E402
from vtest.evaluation import binary_metrics               # noqa: E402
from vtest.features import image_features                # noqa: E402
from vtest.knn import ReferenceModel                      # noqa: E402
from vtest.preprocess import normalize                    # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")
K = 3
FLOORS = [0.001, 0.01, 0.1]
PRIMARY = 0.01


class MeanDistanceModel:
    """B0: оцінка комірки = відстань до середнього еталонного вектора (у стандартизованому просторі)."""

    def __init__(self, floor_rel=0.01):
        self.floor_rel = floor_rel

    def fit(self, ref_features):
        refs = np.stack(ref_features)
        self.mean = refs.mean(axis=0)
        std = refs.std(axis=0)
        self.scale = np.maximum(std, self.floor_rel * (np.abs(self.mean) + 1.0))
        return self

    def score_cells(self, f):
        return np.linalg.norm((f - self.mean) / self.scale, axis=1)

    def calibrate_tau(self, cal_features):
        scores = np.stack([self.score_cells(f) for f in cal_features])
        self.tau = np.maximum(scores.max(axis=0) * MARGIN, TAU_MIN)

    def predict(self, f):
        ratio = self.score_cells(f) / self.tau
        return bool((ratio > 1.0).any())


def load(p):
    return normalize(cv2.imread(str(p)))


def main():
    with open(DATA / "test" / "labels.csv", encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))
    configs = sorted({r["config"] for r in labels})

    feats = {}
    for cfg in configs:
        base = [image_features(load(p)) for p in sorted((DATA / "baselines" / cfg).glob("*.png"))]
        cal = [image_features(load(p)) for p in sorted((DATA / "calibration" / cfg).glob("*.png"))]
        test = [(r, image_features(load(DATA / "test" / r["file"]))) for r in labels if r["config"] == cfg]
        feats[cfg] = (base, cal, test)

    results = {}                                  # (floor, метод) -> список рядків
    for fl in FLOORS:
        for cfg in configs:
            base, cal, test = feats[cfg]
            b = ReferenceModel(k=K, floor_rel=fl).fit(base)
            b.calibrate_tau(cal)
            b0 = MeanDistanceModel(fl).fit(base)
            b0.calibrate_tau(cal)
            for r, f in test:
                results.setdefault((fl, "B"), []).append({**r, "pred": b.predict(f)[0]})
                results.setdefault((fl, "B0"), []).append({**r, "pred": b0.predict(f)})

    def metr(rows):
        return binary_metrics([r["label"] == "defect" for r in rows], [r["pred"] for r in rows])

    print(f"Знімків: {len(labels)} ({sum(r['label'] == 'defect' for r in labels)} з дефектом)\n")
    print(f"{'нижня межа σ':>12} {'метод':>6} | {'precision':>9} {'recall':>7} {'F1':>6} {'FP':>4} {'FN':>4}")
    for fl in FLOORS:
        for name in ("B", "B0"):
            m = metr(results[(fl, name)])
            mark = " *" if fl == PRIMARY else ""
            label = "k-NN (k=3)" if name == "B" else "до середнього"
            print(f"{fl:>12} {name:>6} | {m['precision']:9.3f} {m['recall']:7.3f} {m['f1']:6.3f} "
                  f"{m['fp']:4d} {m['fn']:4d}   {label}{mark}")
    print("(* = основні параметри, зафіксовані заздалегідь)")

    print(f"\nПо конфігураціях (нижня межа σ = {PRIMARY}):")
    for cfg in configs:
        for name in ("B", "B0"):
            m = metr([r for r in results[(PRIMARY, name)] if r["config"] == cfg])
            print(f"  {cfg:24s} {name:3s} precision={m['precision']:.3f} recall={m['recall']:.3f} "
                  f"F1={m['f1']:.3f} FP={m['fp']} FN={m['fn']}")

    print("\nRecall за типами дефектів (знайдено / усього):")
    by_type = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for name in ("B", "B0"):
        for r in results[(PRIMARY, name)]:
            if r["label"] == "defect":
                by_type[r["defect_type"]][name][1] += 1
                by_type[r["defect_type"]][name][0] += int(r["pred"])
    for t, d in sorted(by_type.items()):
        print(f"  {t:14s} B: {d['B'][0]}/{d['B'][1]}   B0: {d['B0'][0]}/{d['B0'][1]}")

    print(f"\nЗнімки, де рішення B і B0 розійшлись (нижня межа σ = {PRIMARY}):")
    bmap = {(r["config"], r["file"]): r["pred"] for r in results[(PRIMARY, "B")]}
    diff = [(r["config"], r["file"], r["label"], bmap[(r["config"], r["file"])], r["pred"])
            for r in results[(PRIMARY, "B0")] if bmap[(r["config"], r["file"])] != r["pred"]]
    if not diff:
        print("  розбіжностей немає: на цьому наборі B і B0 дають однакові рішення.")
    for cfg, f, lab, pb, pb0 in diff:
        print(f"  {f}  (правда: {lab})  B={'дефект' if pb else 'норма'}  B0={'дефект' if pb0 else 'норма'}")

    out = DATA / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "b0_results.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "config", "label", "defect_type", "B", "B0"])
        for r in results[(PRIMARY, "B0")]:
            wr.writerow([r["file"], r["config"], r["label"], r["defect_type"],
                         bmap[(r["config"], r["file"])], r["pred"]])
    print(f"\nЗбережено: {out / 'b0_results.csv'}")


if __name__ == "__main__":
    main()
