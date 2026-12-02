"""Графіки для записки з уже наявних результатів (data/results/*.csv).

Спершу запустіть експерименти (run_pixel, run_knn, run_b0, run_crossbrowser, run_explain --split test),
потім:   python experiments/make_charts.py
Картинки зберігаються в data/results/charts/ (PNG, 200 dpi). Якщо якогось CSV немає, відповідний графік
пропускається з повідомленням.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / __import__("os").environ.get("VT_DATA", "data") / "results"
OUT = RES / "charts"
COLORS = {"A": "#6c8ebf", "B": "#d79b00", "B0": "#82b366"}
NAMES = {"A": "A: піксельний", "B": "B: k-NN", "B0": "B0: до середнього"}
CONFIG_UA = {"chromium_1366x768": "Chromium\n1366×768", "chromium_375x667": "Chromium\n375×667",
             "firefox_1366x768": "Firefox\n1366×768", "firefox_375x667": "Firefox\n375×667"}
TYPE_UA = {"missing": "зникнення", "color": "колір", "shifted": "зсув", "font_size": "шрифт",
           "overlap": "перекриття", "text_overflow": "переповнення"}
TYPE_ORDER = ["missing", "color", "shifted", "font_size", "overlap", "text_overflow"]
CAT_UA = {"missing": "зникнення", "added": "додано", "layout": "геометрія", "color": "колір",
          "other": "інше", "": "не знайдено"}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})


def read(name):
    p = RES / name
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def truth(r):
    return r["label"] == "defect"


def counts(rows, pred):
    tp = sum(truth(r) and pred(r) for r in rows)
    fn = sum(truth(r) and not pred(r) for r in rows)
    fp = sum((not truth(r)) and pred(r) for r in rows)
    tn = sum((not truth(r)) and not pred(r) for r in rows)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, precision=prec, recall=rec, f1=f1)


def method_preds():
    """Повертає {метод: (рядки, функція рішення)} з наявних CSV."""
    out = {}
    pix = read("pixel_results.csv")
    if pix:
        out["A"] = (pix, lambda r: r["predicted"] == "True")
    b0 = read("b0_results.csv")
    if b0:
        out["B"] = (b0, lambda r: r["B"] == "True")
        out["B0"] = (b0, lambda r: r["B0"] == "True")
    elif read("knn_results.csv"):
        out["B"] = (read("knn_results.csv"), lambda r: r["predicted"] == "True")
    return out


def grouped(ax, cats, series, ylabel=None, ylim=(0, 1.12), fmt="{:.2f}"):
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(cats))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, vals, width, label=NAMES.get(name, name),
                      color=COLORS.get(name, None))
        many = len(cats) * n > 14                       # багато стовпчиків: підписи дрібніше й вертикально
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, fmt.format(v), ha="center", va="bottom",
                    fontsize=7 if many else 9, rotation=90 if many else 0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)


def legend_top(ax, n):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=n, frameon=False)


def save(fig, name, rect=None):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect) if rect else fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("збережено:", OUT / name)


def chart_methods(mp):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cats = ["Precision", "Recall", "F1"]
    series = {}
    for m, (rows, pred) in mp.items():
        c = counts(rows, pred)
        series[m] = [c["precision"], c["recall"], c["f1"]]
    grouped(ax, cats, series)
    n = len(next(iter(mp.values()))[0])
    ax.set_title(f"Порівняння методів на тесті ({n} знімків)", pad=34)
    legend_top(ax, len(series))
    save(fig, "01_methods_comparison.png")


def chart_by_type(mp):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    series = {}
    for m, (rows, pred) in mp.items():
        vals = []
        for t in TYPE_ORDER:
            sub = [r for r in rows if truth(r) and r["defect_type"] == t]
            vals.append(sum(pred(r) for r in sub) / len(sub) if sub else 0.0)
        series[m] = vals
    grouped(ax, [TYPE_UA[t] for t in TYPE_ORDER], series, ylabel="Recall")
    ax.set_title("Частка знайдених дефектів за типами", pad=34)
    legend_top(ax, len(series))
    save(fig, "02_recall_by_type.png")


def chart_by_config(mp):
    rows0 = next(iter(mp.values()))[0]
    fig, ax = plt.subplots(figsize=(max(9, 1.2 * len({r["config"] for r in rows0})), 4.8))
    configs = sorted({r["config"] for r in rows0})
    def label(c):
        page, name = (c.split("/") + [""])[:2] if "/" in c else ("form", c)
        return CONFIG_UA.get(name, name) if page == "form" else f"{page}\n{name.replace('_', chr(10))}"
    series = {}
    for m, (rows, pred) in mp.items():
        series[m] = [counts([r for r in rows if r["config"] == c], pred)["f1"] for c in configs]
    grouped(ax, [label(c) for c in configs], series, ylabel="F1")
    ax.set_title("F1 за конфігураціями (браузер і розмір вікна)", pad=34)
    legend_top(ax, len(series))
    save(fig, "03_f1_by_config.png")


def chart_crossbrowser(rows):
    groups = sorted({(r.get("page", ""), r["viewport"]) for r in rows})
    ncols = min(len(groups), 3)
    nrows = -(-len(groups) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5 * ncols, 5.2 * nrows), squeeze=False)
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    for ax, (page, vp) in zip(axes.flat, groups):
        sub = [r for r in rows if r.get("page", "") == page and r["viewport"] == vp]
        pairs = sorted({(r["baselines_from"], r["images_from"]) for r in sub},
                       key=lambda p: (p[0] != p[1], p))
        labels = [f"{a.capitalize()}\n→ {b.capitalize()}\n" + ("(свої)" if a == b else "(чужі)")
                  for a, b in pairs]
        series = {}
        for m in ("A", "B"):
            vals = []
            for a, b in pairs:
                hit = [r for r in sub if r["method"] == m and r["baselines_from"] == a and r["images_from"] == b]
                vals.append(float(hit[0]["fpr"]) if hit else 0.0)
            series[m] = vals
        grouped(ax, labels, series, ylabel="Частка хибних тривог (FPR)", ylim=(0, 1.15))
        ax.set_xlabel("еталони з браузера → знімки з браузера")
        ax.set_title((f"{page}, " if page else "") + f"вікно {vp}", pad=34)
        legend_top(ax, len(series))
    fig.suptitle("Кросбраузерність: що буде, якщо взяти чужі еталони", y=0.995, fontsize=13)
    save(fig, "04_crossbrowser_fpr.png", rect=(0, 0, 1, 0.94))


def chart_explainer(rows):
    exp_cats = ["missing", "layout", "color"]
    pred_cats = ["missing", "added", "layout", "color", "other", ""]
    mat = np.zeros((len(exp_cats), len(pred_cats)), int)
    for r in rows:
        if r["expected"] in exp_cats:
            p = r["top_category"] if r["top_category"] in pred_cats else ""
            mat[exp_cats.index(r["expected"]), pred_cats.index(p)] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    im = ax1.imshow(mat, cmap="Blues")
    ax1.set_xticks(range(len(pred_cats)))
    ax1.set_xticklabels([CAT_UA[c] for c in pred_cats], rotation=20)
    ax1.set_yticks(range(len(exp_cats)))
    ax1.set_yticklabels([CAT_UA[c] for c in exp_cats])
    ax1.set_xlabel("Що сказав пояснювач")
    ax1.set_ylabel("Правильна категорія")
    ax1.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax1.text(j, i, int(mat[i, j]), ha="center", va="center",
                     color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=12)
    ax1.set_title("Матриця: правильне й визначене")

    accs, ns = [], []
    for t in TYPE_ORDER:
        sub = [r for r in rows if r["defect_type"] == t]
        ns.append(len(sub))
        accs.append(sum(r["top_ok"] == "True" for r in sub) / len(sub) if sub else 0.0)
    bars = ax2.bar([TYPE_UA[t] for t in TYPE_ORDER], accs, color="#82b366")
    for b, v, n in zip(bars, accs, ns):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{round(v * n)}/{n}", ha="center", fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Частка вірно пояснених")
    ax2.set_title("Точність пояснювача за типами")
    ax2.tick_params(axis="x", rotation=25)
    total_ok = sum(r["top_ok"] == "True" for r in rows)
    fig.suptitle(f"Пояснювач на правилах (тест): вірно {total_ok} з {len(rows)}", y=0.995, fontsize=13)
    save(fig, "05_explainer.png", rect=(0, 0, 1, 0.94))


def main():
    mp = method_preds()
    if mp:
        chart_methods(mp)
        chart_by_type(mp)
        chart_by_config(mp)
    else:
        print("пропущено графіки 1-3: немає pixel_results.csv / b0_results.csv / knn_results.csv")
    cb = read("crossbrowser.csv")
    if cb:
        chart_crossbrowser(cb)
    else:
        print("пропущено графік 4: немає crossbrowser.csv (запустіть run_crossbrowser.py)")
    ex = read("explain_test.csv")
    if ex:
        chart_explainer(ex)
    else:
        print("пропущено графік 5: немає explain_test.csv (запустіть run_explain.py --split test)")


if __name__ == "__main__":
    main()