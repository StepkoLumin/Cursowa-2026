"""Оцінка пояснювача на правилах: чи правильно він визначає ТИП зміни в місці дефекту.

Запуск з кореня проєкту:
    python experiments/run_explain.py --split validation     # налаштування порогів (десктоп)
    python experiments/run_explain.py --split test           # остаточна оцінка (пороги заморожено)
Пояснюються лише області, які знайшов k-NN. Типи дефектів у розмітці відомі, тому якість
пояснень вимірюється автоматично.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest.features import image_features               # noqa: E402
from vtest.pixel_diff import build_references, closest_reference            # noqa: E402
from vtest.knn import ReferenceModel                    # noqa: E402
from vtest.preprocess import normalize                  # noqa: E402
from vtest.verify import cells_for_bbox                 # noqa: E402
from vtest import explain as ex                         # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")
K, FLOOR = 3, 0.01


def load(p):
    return normalize(cv2.imread(str(p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "validation"], default="test")
    ap.add_argument("--only", default="")
    ap.add_argument("--quiet", action="store_true", help="не друкувати приклади пояснень")
    args = ap.parse_args()

    folder = DATA / args.split
    with open(folder / "labels.csv", encoding="utf-8") as fh:
        labels = [r for r in csv.DictReader(fh) if args.only in r["config"]]
    configs = sorted({r["config"] for r in labels})

    rows, false_alarm_regions, ok_images, ok_flagged = [], 0, 0, 0
    for cfg in configs:
        base_imgs = [load(p) for p in sorted((DATA / "baselines" / cfg).glob("*.png"))]
        cal = [image_features(load(p)) for p in sorted((DATA / "calibration" / cfg).glob("*.png"))]
        model = ReferenceModel(k=K, floor_rel=FLOOR).fit([image_features(i) for i in base_imgs])
        model.calibrate_tau(cal)
        refs = build_references(base_imgs, cfg)   # окремі еталони для різних станів

        for r in (x for x in labels if x["config"] == cfg):
            img = load(folder / r["file"])
            h, w = img.shape[:2]
            feats = image_features(img)
            _, _, ratio = model.predict(feats)
            ref, _, _ = closest_reference(img, refs)
            expls = ex.explain(ratio, ref, img)

            if r["label"] != "defect":
                ok_images += 1
                if expls:
                    ok_flagged += 1
                    false_alarm_regions += len(expls)
                continue

            truth = set(cells_for_bbox(tuple(float(r[k]) for k in ("x", "y", "w", "h")), (w, h)))
            expected = ex.EXPECTED_CATEGORY[r["defect_type"]]
            hits = [e for e in expls if set(e.cells) & truth]
            top = max(hits, key=lambda e: e.max_ratio) if hits else None
            rows.append({
                "file": r["file"], "config": cfg, "mutation": r["mutation"], "defect_type": r["defect_type"],
                "expected": expected, "detected": bool(hits),
                "top_category": top.category if top else "",
                "top_ok": bool(top and top.category == expected),
                "any_ok": any(e.category == expected for e in hits),
                "text": top.text if top else "", "n_regions": len(expls),
                "evidence": top.evidence if top else {},
            })

    if not rows:
        print("Немає дефектних знімків для оцінки.")
        return

    n = len(rows)
    det = sum(r["detected"] for r in rows)
    print(f"\nПОЯСНЮВАЧ НА ПРАВИЛАХ, набір: {args.split}, дефектних знімків: {n}")
    print(f"Область дефекту виявлена k-NN: {det}/{n}")
    print(f"Тип визначено вірно (область з найвищим відхиленням): {sum(r['top_ok'] for r in rows)}/{n}")
    print(f"Тип вірний серед усіх областей у місці дефекту:         {sum(r['any_ok'] for r in rows)}/{n}")

    print("\nЗа типами дефектів (знайдено / тип вірно / вірно серед усіх), очікувана категорія:")
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["defect_type"]].append(r)
    for t, rs in sorted(by_type.items()):
        print(f"  {t:14s} -> {ex.EXPECTED_CATEGORY[t]:8s} {sum(x['detected'] for x in rs):2d}/{len(rs):2d} | "
              f"{sum(x['top_ok'] for x in rs):2d}/{len(rs):2d} | {sum(x['any_ok'] for x in rs):2d}/{len(rs):2d}")

    print("\nМатриця: очікувана категорія (рядки) -> що сказав пояснювач (стовпці)")
    cats = ["missing", "added", "layout", "color", "other", ""]
    print(f"{'':10s}" + "".join(f"{(c or 'немає'):>10s}" for c in cats))
    for exp_c in ["missing", "layout", "color"]:
        cnt = Counter(r["top_category"] for r in rows if r["expected"] == exp_c)
        print(f"{exp_c:10s}" + "".join(f"{cnt.get(c, 0):10d}" for c in cats))

    print(f"\nНормальних знімків, де k-NN позначив області: {ok_flagged}/{ok_images} "
          f"(областей усього {false_alarm_regions}); для них пояснення не оцінюються.")

    if not args.quiet:
        print("\nПриклади пояснень:")
        seen = set()
        for r in rows:
            if r["mutation"] in seen:
                continue
            seen.add(r["mutation"])
            mark = "OK " if r["top_ok"] else "ПОМ"
            print(f"  [{mark}] {r['mutation']:20s} (очікувано {r['expected']:8s}) {r['text'] or 'область не виявлена'}")

    out = DATA / "results"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["file", "config", "mutation", "defect_type", "expected", "detected", "top_category",
            "top_ok", "any_ok", "n_regions", "text", "evidence"]
    with open(out / f"explain_{args.split}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nЗбережено: {out / ('explain_' + args.split + '.csv')}")


if __name__ == "__main__":
    main()
