"""Експеримент C (лише LLM) і D (LLM + перевірка k-NN) у порівнянні з A і B.

Запуск з кореня проєкту (змінні GEMINI_API_KEY і GEMINI_MODEL мають бути задані):
    python experiments/run_llm.py --only chromium_1366x768     # спершу один набір (23 знімки)
    python experiments/run_llm.py                              # усі конфігурації (92 знімки)
Відповіді моделі кешуються в data/llm_cache/: перезапуск не робить нових викликів.
Заздалегідь запустіть run_pixel.py і run_knn.py (потрібні їхні CSV з результатами A і B).

Методи:
  A  піксельна різниця            B  k-NN сам по знімку
  C  лише LLM (будь-яке твердження = дефект, без перевірки)
  D0 LLM + k-NN: твердження підтверджене, якщо ratio > 1 в названих комірках
  D1 те саме, але разом із сусідніми комірками (LLM вказує місце наближено)
Знімок вважається дефектним у C, якщо є хоча б одне твердження, у D - якщо підтверджено хоча б одне.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest import llm_client                                         # noqa: E402
from vtest.features import image_features                            # noqa: E402
from vtest.knn import ReferenceModel                                 # noqa: E402
from vtest.pixel_diff import build_reference                         # noqa: E402
from vtest.preprocess import normalize                               # noqa: E402
from vtest.verify import cells_for_bbox, verify_claims               # noqa: E402
from vtest.evaluation import binary_metrics                          # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")
K, FLOOR = 3, 0.01      # основні параметри k-NN (як у run_knn.py)
METHODS = [("A", "A: піксельний"), ("B", "B: k-NN"), ("C", "C: лише LLM"),
           ("D0", "D0: LLM+k-NN строго"), ("D1", "D1: LLM+k-NN +-1 комірка")]


def load(path):
    return normalize(cv2.imread(str(path)))


def read_pred(path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return {r["file"]: r["predicted"] == "True" for r in csv.DictReader(fh)}


def table(rows, title):
    print(f"\n{title}  (знімків: {len(rows)})")
    print(f"{'метод':27s} {'precision':>9} {'recall':>7} {'F1':>6} {'FP':>4} {'FN':>4}")
    for key, name in METHODS:
        if any(r[key] is None for r in rows):
            continue
        m = binary_metrics([r["label"] == "defect" for r in rows], [bool(r[key]) for r in rows])
        print(f"{name:27s} {m['precision']:9.3f} {m['recall']:7.3f} {m['f1']:6.3f} {m['fp']:4d} {m['fn']:4d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="частина назви конфігурації, напр. chromium_1366x768")
    args = ap.parse_args()
    if llm_client.BACKEND == "gemini" and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print("УВАГА: не задано GEMINI_API_KEY; працюватимуть лише відповіді, що вже є в кеші.")

    with open(DATA / "test" / "labels.csv", encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))
    configs = sorted({r["config"] for r in labels if args.only in r["config"]})
    pixel = read_pred(DATA / "results" / "pixel_results.csv")
    knn = read_pred(DATA / "results" / "knn_results.csv")
    print(f"Бекенд: {llm_client.BACKEND}, модель: {llm_client._model_name()}")

    rows, claim_rows, stopped = [], [], False
    for cfg in configs:
        base_imgs = [load(p) for p in sorted((DATA / "baselines" / cfg).glob("*.png"))]
        cal_imgs = [load(p) for p in sorted((DATA / "calibration" / cfg).glob("*.png"))]
        model = ReferenceModel(k=K, floor_rel=FLOOR).fit([image_features(i) for i in base_imgs])
        model.calibrate_tau([image_features(i) for i in cal_imgs])
        ref = build_reference(base_imgs)         # еталонне зображення, яке бачить LLM
        print(f"\n== {cfg}")

        for r in (x for x in labels if x["config"] == cfg):
            img = load(DATA / "test" / r["file"])
            h, w = img.shape[:2]
            t0 = time.perf_counter()
            _, _, ratio = model.predict(image_features(img))
            knn_ms = (time.perf_counter() - t0) * 1000
            try:
                claims, raw = llm_client.find_claims(ref, img)
            except Exception as e:                                   # noqa: BLE001
                print(f"[{r['file']}] помилка LLM: {type(e).__name__}: {str(e)[:150]}")
                print("Зупиняюся. Усе вже отримане збережено в кеші: запустіть команду пізніше ще раз.")
                stopped = True
                break
            llm_s = llm_client.LAST_LATENCY
            v0 = verify_claims(claims, ratio, dilate=0)
            v1 = verify_claims(claims, ratio, dilate=1)

            truth = set()
            if r["label"] == "defect" and r["w"] != "":
                truth = set(cells_for_bbox(tuple(float(r[k]) for k in ("x", "y", "w", "h")), (w, h)))
            for c, a, b in zip(claims, v0, v1):
                loc = bool(set(c.cells) & truth)
                claim_rows.append({"file": r["file"], "type": c.defect_type, "loc_true": loc,
                                   "type_true": loc and c.defect_type == r["defect_type"],
                                   "d0": a.confirmed, "d1": b.confirmed,
                                   "cells": " ".join(llm_client.cell_label(i) for i in c.cells),
                                   "description": c.description})
            row = {**r, "A": pixel.get(r["file"]), "B": knn.get(r["file"]),
                   "C": len(claims) > 0, "D0": any(v.confirmed for v in v0),
                   "D1": any(v.confirmed for v in v1), "n_claims": len(claims),
                   "llm_s": llm_s, "knn_ms": knn_ms}
            rows.append(row)
            print(f"  {r['file'].split('__')[-1][:-4]:22s} [{r['label']:6s}] тверджень={len(claims)}  "
                  f"C={'дефект' if row['C'] else 'норма':6s} D0={'дефект' if row['D0'] else 'норма':6s} "
                  f"D1={'дефект' if row['D1'] else 'норма'}")
        if stopped:
            break

    if not rows:
        return
    if stopped:
        print("\n!!! Прогін неповний: нижче лише оброблені знімки.")

    # ---------------- підсумки ----------------
    table(rows, "=== УСІ оброблені знімки ===")
    for cfg in configs:
        sub = [r for r in rows if r["config"] == cfg]
        if sub:
            table(sub, f"--- {cfg}")

    print("\nRecall за типами дефектів (знайдено/усього):")
    types = sorted({r["defect_type"] for r in rows if r["label"] == "defect"})
    print(f"{'тип':15s}" + "".join(f"{k:>7s}" for k, _ in METHODS))
    for t in types:
        sub = [r for r in rows if r["label"] == "defect" and r["defect_type"] == t]
        cells = []
        for k, _ in METHODS:
            cells.append("n/a" if any(r[k] is None for r in sub) else f"{sum(bool(r[k]) for r in sub)}/{len(sub)}")
        print(f"{t:15s}" + "".join(f"{c:>7s}" for c in cells))

    good = [c for c in claim_rows if c["loc_true"]]
    bad = [c for c in claim_rows if not c["loc_true"]]
    print(f"\nТВЕРДЖЕННЯ LLM: усього {len(claim_rows)}; "
          f"з правильним місцем (перетин з областю дефекту): {len(good)}; хибних або не в тому місці: {len(bad)}")
    if good:
        print(f"  серед правильних за місцем: тип визначено вірно у {sum(c['type_true'] for c in good)}/{len(good)}")
    for key, name in (("d0", "D0 строго"), ("d1", "D1 +-1 комірка")):
        print(f"  {name}: k-NN підтвердив {sum(c[key] for c in good)}/{len(good)} правильних "
              f"і {sum(c[key] for c in bad)}/{len(bad)} хибних тверджень")

    print("\nЩО ЗМІНИЛА ПЕРЕВІРКА k-NN на рівні знімків (C -> D):")
    for key, name in (("D0", "D0"), ("D1", "D1")):
        removed_ok = sum(1 for r in rows if r["C"] and not r[key] and r["label"] == "ok")
        lost_def = sum(1 for r in rows if r["C"] and not r[key] and r["label"] == "defect")
        print(f"  {name}: прибрано хибних тривог (норма) - {removed_ok}; втрачено справжніх виявлень - {lost_def}")

    llm_times = [r["llm_s"] for r in rows if r["llm_s"] is not None]
    if llm_times:
        print(f"\nЧАС: відповідь LLM у середньому {sum(llm_times) / len(llm_times):.1f} с "
              f"(виміряно для {len(llm_times)} з {len(rows)} знімків); "
              f"ознаки + k-NN {sum(r['knn_ms'] for r in rows) / len(rows):.0f} мс")

    out = DATA / "results"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["file", "config", "label", "defect_type", "mutation", "n_claims", "A", "B", "C", "D0", "D1",
            "llm_s", "knn_ms"]
    with open(out / "llm_results.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    ckeys = ["file", "type", "cells", "description", "loc_true", "type_true", "d0", "d1"]
    with open(out / "llm_claims.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=ckeys)
        wr.writeheader()
        wr.writerows(claim_rows)
    print(f"\nЗбережено: {out / 'llm_results.csv'} і {out / 'llm_claims.csv'}")


if __name__ == "__main__":
    main()