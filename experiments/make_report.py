"""HTML-звіт: для кожного знімка еталон, поточний знімок із виділеними областями, вердикти методів
(A піксельний, B k-NN) і пояснення на правилах.

Запуск з кореня проєкту:
    python experiments/make_report.py                    # тестовий набір -> data/reports/test/index.html
    python experiments/make_report.py --split validation
    python experiments/make_report.py --only chromium    # лише частина конфігурацій
Червоні/кольорові рамки - області, які знайшов k-NN (номер = номер пояснення); зелена рамка - справжня
область дефекту з розмітки.
"""
import argparse
import csv
import html
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest import explain as ex                                                   # noqa: E402
from vtest.config import GRID                                                     # noqa: E402
from vtest.features import image_features                                         # noqa: E402
from vtest.knn import ReferenceModel                                              # noqa: E402
from vtest.pixel_diff import build_references, closest_reference, calibrate_threshold    # noqa: E402
from vtest.preprocess import normalize                                            # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")
K, FLOOR = 3, 0.01
CAT_UA = {"missing": "зник елемент", "added": "додано вміст", "layout": "змінилась геометрія",
          "color": "змінився колір", "other": "інше"}
CAT_BGR = {"missing": (60, 60, 230), "added": (0, 150, 255), "layout": (200, 60, 192),
           "color": (230, 150, 30), "other": (130, 130, 130)}
CAT_CSS = {"missing": "#e53935", "added": "#fb8c00", "layout": "#c03cc8", "color": "#1e96e6", "other": "#828282"}


def load(p):
    return normalize(cv2.imread(str(p)))


def rect_of(cells, h, w, grid=GRID):
    cols, rows = grid
    xs0, ys0, xs1, ys1 = [], [], [], []
    for idx in cells:
        r, c = divmod(idx, cols)
        xs0.append(c * w // cols); xs1.append((c + 1) * w // cols)
        ys0.append(r * h // rows); ys1.append((r + 1) * h // rows)
    return min(xs0), min(ys0), max(xs1), max(ys1)


def annotate(img, expls, gt):
    out = img.copy()
    h, w = out.shape[:2]
    if gt:
        x, y, bw, bh = [int(float(v)) for v in gt]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (60, 180, 60), 2)
    for i, e in enumerate(expls, 1):
        x0, y0, x1, y1 = rect_of(e.cells, h, w)
        col = CAT_BGR[e.category]
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 3)
        cv2.rectangle(out, (x0, y0), (x0 + 30, y0 + 26), col, -1)
        cv2.putText(out, str(i), (x0 + 8, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def save_jpg(img, path, width=900):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def verdict_span(name, pred, truth):
    ok = pred == truth
    cls = "ok" if ok else "bad"
    return (f'<span class="v {cls}">{name}: <b>{"дефект" if pred else "норма"}</b> '
            f'{"✓" if ok else "✗"}</span>')


CSS = """
:root{--bg:#f4f6f8;--fg:#1c2330;--card:#fff;--muted:#667;--line:#dde2ea;--ok:#2e7d32;--bad:#c62828}
@media (prefers-color-scheme:dark){:root{--bg:#12161f;--fg:#e8ecf4;--card:#1b2130;--muted:#9aa6bd;--line:#2c3447;--ok:#66bb6a;--bad:#ef5350}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 Arial,Helvetica,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:24px 16px 60px}
h1{margin:0 0 6px;font-size:26px}.sub{color:var(--muted);margin:0 0 18px}
.stats{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:16px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 16px}
.stat b{display:block;font-size:22px}.stat span{color:var(--muted);font-size:13px}
.filters{display:flex;gap:8px;margin:14px 0 20px;flex-wrap:wrap}
.filters button{border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:999px;padding:6px 14px;cursor:pointer;font-size:14px}
.filters button.on{background:var(--fg);color:var(--bg)}
.legend{color:var(--muted);font-size:13px;margin-bottom:18px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 4px 0 12px;vertical-align:-1px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:18px}
.card h3{margin:0;font-size:17px}.head{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:baseline;margin-bottom:8px}
.tag{font-size:12px;color:var(--muted);border:1px solid var(--line);border-radius:999px;padding:1px 10px}
.truth{font-size:13px;color:var(--muted)}
.verdicts{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.v{border-radius:8px;padding:3px 10px;font-size:14px;border:1px solid var(--line)}
.v.ok{color:var(--ok);border-color:var(--ok)}.v.bad{color:var(--bad);border-color:var(--bad)}
.imgs{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
figure{margin:0}figure img{width:100%;max-height:520px;object-fit:contain;border:1px solid var(--line);border-radius:8px;background:#000}
figcaption{font-size:13px;color:var(--muted);margin-top:4px;text-align:center}
ol.expl{margin:12px 0 0;padding-left:0;list-style:none;display:grid;gap:6px}
ol.expl li{border-left:5px solid;padding:4px 10px;background:rgba(128,128,128,.08);border-radius:0 6px 6px 0}
.none{color:var(--muted);margin-top:10px;font-size:14px}
@media (max-width:800px){.imgs{grid-template-columns:1fr}}
"""

JS = """
const btns=document.querySelectorAll('[data-f]');
btns.forEach(b=>b.onclick=()=>{const f=b.dataset.f;
 document.querySelectorAll('.card').forEach(c=>{
  c.style.display=(f==='all'||(f==='defect'&&c.dataset.label==='defect')||(f==='ok'&&c.dataset.label==='ok')||(f==='wrong'&&c.dataset.wrong==='1'))?'':'none';});
 btns.forEach(x=>x.classList.toggle('on',x===b));});
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "validation"], default="test")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    folder = DATA / args.split
    with open(folder / "labels.csv", encoding="utf-8") as fh:
        labels = [r for r in csv.DictReader(fh) if args.only in r["config"]]
    configs = sorted({r["config"] for r in labels})
    out_dir = DATA / "reports" / args.split
    (out_dir / "img").mkdir(parents=True, exist_ok=True)

    cards, n_total, n_def, a_ok, b_ok = [], 0, 0, 0, 0
    for cfg in configs:
        tag = cfg.replace("/", "_")
        base_imgs = [load(p) for p in sorted((DATA / "baselines" / cfg).glob("*.png"))]
        cal_imgs = [load(p) for p in sorted((DATA / "calibration" / cfg).glob("*.png"))]
        model = ReferenceModel(k=K, floor_rel=FLOOR).fit([image_features(i) for i in base_imgs])
        model.calibrate_tau([image_features(i) for i in cal_imgs])
        refs = build_references(base_imgs, cfg)
        # І калібрування, і тестування вибирають еталон за однаковим правилом.
        thr = calibrate_threshold([closest_reference(i, refs)[1] for i in cal_imgs])
        ref_names = []
        for j, reference in enumerate(refs):
            name = f"ref_{tag}_state{j}.jpg" if len(refs) > 1 else f"ref_{tag}.jpg"
            save_jpg(reference, out_dir / "img" / name)
            ref_names.append(name)
        print(f"== {cfg}: звіт для {sum(r['config'] == cfg for r in labels)} знімків")

        for r in (x for x in labels if x["config"] == cfg):
            img = load(folder / r["file"])
            feats = image_features(img)
            pred_b, _, ratio = model.predict(feats)
            ref, a_score, state = closest_reference(img, refs)
            pred_a = a_score > thr
            expls = ex.explain(ratio, ref, img)
            ref_name = ref_names[state]
            ref_caption = (f"Еталон (стан {state}, медіана {len(base_imgs[state::2])} знімків)"
                           if len(refs) > 1 else f"Еталон (медіана {len(base_imgs)} знімків)")
            truth = r["label"] == "defect"
            gt = (r["x"], r["y"], r["w"], r["h"]) if truth and r["w"] != "" else None

            stem = Path(r["file"]).stem
            save_jpg(img, out_dir / "img" / f"{stem}_cur.jpg")
            save_jpg(annotate(img, expls, gt), out_dir / "img" / f"{stem}_ann.jpg")

            n_total += 1
            n_def += truth
            a_ok += (pred_a == truth)
            b_ok += (pred_b == truth)
            wrong = int(pred_a != truth or pred_b != truth)
            title = r["mutation"] if r["mutation"] != "clean" else stem.split("__")[-1]
            truth_txt = (f"правда: дефект ({html.escape(r['defect_type'])})" if truth
                         else "правда: норма")
            if expls:
                items = "".join(
                    f'<li style="border-color:{CAT_CSS[e.category]}"><b>{i} · {CAT_UA[e.category]}</b>. '
                    f'{html.escape(e.text)}</li>' for i, e in enumerate(expls, 1))
                expl_html = f'<ol class="expl">{items}</ol>'
            else:
                expl_html = '<div class="none">k-NN не знайшов відхилень, пояснювати нічого.</div>'
            cards.append(f"""
<section class="card" data-label="{'defect' if truth else 'ok'}" data-wrong="{wrong}">
 <div class="head"><h3>{html.escape(title)}</h3><span class="tag">{html.escape(cfg)}</span>
  <span class="truth">{truth_txt}</span></div>
 <div class="verdicts">{verdict_span('A піксельний', pred_a, truth)}{verdict_span('B k-NN', pred_b, truth)}</div>
 <div class="imgs">
  <figure><a href="img/{ref_name}" target="_blank"><img src="img/{ref_name}" alt=""></a><figcaption>{ref_caption}</figcaption></figure>
  <figure><a href="img/{stem}_cur.jpg" target="_blank"><img src="img/{stem}_cur.jpg" alt=""></a><figcaption>Поточний знімок</figcaption></figure>
  <figure><a href="img/{stem}_ann.jpg" target="_blank"><img src="img/{stem}_ann.jpg" alt=""></a><figcaption>Знайдені області (кольорові) і справжня область дефекту (зелена)</figcaption></figure>
 </div>{expl_html}
</section>""")

    legend = "".join(f'<i style="background:{CAT_CSS[c]}"></i>{CAT_UA[c]}' for c in ("missing", "added", "layout", "color", "other"))
    page = f"""<!DOCTYPE html>
<html lang="uk"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Звіт візуального тестування ({args.split})</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>Звіт візуального тестування</h1>
<p class="sub">Набір: {args.split}. Метод A: піксельне порівняння. Метод B: k-NN по комірках сітки {GRID[0]}×{GRID[1]}. Пояснення: правила if-else за контурами й кольором.</p>
<div class="stats">
 <div class="stat"><b>{n_total}</b><span>знімків</span></div>
 <div class="stat"><b>{n_def}</b><span>з дефектом</span></div>
 <div class="stat"><b>{a_ok} / {n_total}</b><span>правильних рішень A</span></div>
 <div class="stat"><b>{b_ok} / {n_total}</b><span>правильних рішень B</span></div>
</div>
<div class="filters">
 <button data-f="all" class="on">Усі</button><button data-f="defect">З дефектом</button>
 <button data-f="ok">Нормальні</button><button data-f="wrong">Помилки методів</button>
</div>
<div class="legend">Тип зміни, який визначив пояснювач:{legend}</div>
{''.join(cards)}
</div><script>{JS}</script></body></html>"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    print(f"\nГотово: {out_dir / 'index.html'}  (відкрийте у браузері)")


if __name__ == "__main__":
    main()
