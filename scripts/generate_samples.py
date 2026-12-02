"""Генерує еталони та розмічений тестовий набір.

Запуск з кореня проєкту:
    python scripts/generate_samples.py --baselines 20 --clean 10
Результат:
    data/baselines/<page>/<browser>_<WxH>/000.png ...  + manifest.csv (яка варіація в якому еталоні)
    data/test/<config>__<mutation>.png  +  data/test/labels.csv
"""
import argparse, csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest.config import RunConfig, BASELINES_DIR, DATA_DIR     # noqa: E402
from vtest.browser import capture                               # noqa: E402
from vtest.mutations import MUTATIONS                           # noqa: E402
from vtest.variations import baseline_variation                 # noqa: E402

URL = (ROOT / "test_app" / "index.html").as_uri()
CONFIGS = [
    RunConfig("form", URL, "chromium", (1366, 768)),
    RunConfig("form", URL, "chromium", (375, 667)),
    RunConfig("form", URL, "firefox", (1366, 768)),
    RunConfig("form", URL, "firefox", (375, 667)),
    # RunConfig("form", URL, "webkit", (1366, 768)),    # за бажанням: WebKit
]


def union(a, b):
    boxes = [x for x in (a, b) if x]
    if not boxes:
        return ("", "", "", "")
    x1 = min(b["x"] for b in boxes); y1 = min(b["y"] for b in boxes)
    x2 = max(b["x"] + b["width"] for b in boxes); y2 = max(b["y"] + b["height"] for b in boxes)
    return (round(x1), round(y1), round(x2 - x1), round(y2 - y1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=int, default=20)
    ap.add_argument("--clean", type=int, default=10, help="чистих тестових знімків без змін (мітка ok)")
    ap.add_argument("--seed", type=int, default=42, help="seed для варіацій еталонів")
    args = ap.parse_args()

    test_dir = DATA_DIR / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for cfg in CONFIGS:
        tag = cfg.key.replace("/", "_")
        print(f"== {cfg.key}")

        # 1) еталони: кожен знімок у новому запуску браузера + контрольована варіація
        base_dir = BASELINES_DIR / cfg.key
        base_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for i in range(args.baselines):
            css = baseline_variation(i, args.seed)
            capture(cfg, base_dir / f"{i:03d}.png", extra_css=css)
            manifest.append([f"{i:03d}.png", css.replace("\n", " ")])
        with open(base_dir / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["file", "variation_css"])
            wr.writerows(manifest)

        # 2) чисті тестові знімки (БЕЗ варіацій, окремі від еталонів!)
        for i in range(args.clean):
            f = test_dir / f"{tag}__clean_{i:02d}.png"
            capture(cfg, f)
            rows.append([f.name, cfg.key, "ok", "none", "clean", "", "", "", ""])

        # 3) знімки зі змінами
        for m in MUTATIONS:
            f = test_dir / f"{tag}__{m.name}.png"
            info = capture(cfg, f, extra_css=m.css, track_selector=m.selector)
            rows.append([f.name, cfg.key, m.kind, m.defect_type, m.name, *union(info["before"], info["after"])])

    with open(test_dir / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "config", "label", "defect_type", "mutation", "x", "y", "w", "h"])
        wr.writerows(rows)
    print(f"Готово: {len(rows)} тестових знімків, мітки у {test_dir / 'labels.csv'}")


if __name__ == "__main__":
    main()