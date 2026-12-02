"""Метрики для порівняння підходів (дефект = позитивний клас). Спільні для піксельного, k-NN та інших."""
from collections import defaultdict


def binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1, fpr=fpr)


def print_report(title: str, rows: list[dict]) -> dict:
    """rows: dicts з ключами label ("defect"/"ok"), defect_type, mutation, predicted (bool), time_ms."""
    y_true = [r["label"] == "defect" for r in rows]
    y_pred = [bool(r["predicted"]) for r in rows]
    m = binary_metrics(y_true, y_pred)
    avg_ms = sum(r["time_ms"] for r in rows) / max(len(rows), 1)

    print(f"\n=== {title}  (знімків: {len(rows)}) ===")
    print(f"TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
    print(f"precision={m['precision']:.3f}  recall={m['recall']:.3f}  F1={m['f1']:.3f}  "
          f"частка хибних спрацювань (FPR)={m['fpr']:.3f}  час/знімок={avg_ms:.1f} мс")

    by_type = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["label"] == "defect":
            by_type[r["defect_type"]][1] += 1
            by_type[r["defect_type"]][0] += int(bool(r["predicted"]))
    print("Recall за типами дефектів:")
    for t, (hit, total) in sorted(by_type.items()):
        print(f"  {t:15s} {hit}/{total}")

    fps = sorted({r["mutation"] for r in rows if r["label"] == "ok" and r["predicted"]})
    fns = sorted({r["mutation"] for r in rows if r["label"] == "defect" and not r["predicted"]})
    print("Хибні спрацювання (ok, позначені як дефект):", ", ".join(fps) or "немає")
    print("Пропущені дефекти:", ", ".join(fns) or "немає")
    return m