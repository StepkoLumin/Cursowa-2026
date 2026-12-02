"""Генерує ВАЛІДАЦІЙНИЙ набір дефектів (інші, ніж у тесті) у data/validation/.

Запуск з кореня проєкту:
    python scripts/generate_validation.py            # усі десктопні конфігурації
    python scripts/generate_validation.py --only chromium
Для налаштування порогів пояснювача (explain.py). Тестовий набір не чіпає.
"""
import argparse, csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vtest.config import DATA_DIR                      # noqa: E402
from vtest.browser import capture                      # noqa: E402
from vtest.val_mutations import VAL_MUTATIONS          # noqa: E402
from generate_samples import CONFIGS, union            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="частина назви браузера/конфігурації")
    args = ap.parse_args()

    out_dir = DATA_DIR / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cfg in CONFIGS:
        if cfg.viewport[0] < 1000 or args.only not in cfg.key:      # лише десктопні вікна
            continue
        tag = cfg.key.replace("/", "_")
        print(f"== {cfg.key}")
        for m in VAL_MUTATIONS:
            f = out_dir / f"{tag}__{m.name}.png"
            info = capture(cfg, f, extra_css=m.css, track_selector=m.selector)
            rows.append([f.name, cfg.key, m.kind, m.defect_type, m.name, *union(info["before"], info["after"])])

    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "config", "label", "defect_type", "mutation", "x", "y", "w", "h"])
        wr.writerows(rows)
    print(f"Готово: {len(rows)} валідаційних знімків, мітки у {out_dir / 'labels.csv'}")


if __name__ == "__main__":
    main()
