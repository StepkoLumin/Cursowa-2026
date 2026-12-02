"""Генерує калібрувальний набір (допустимі зміни) у data/calibration/<config>/.

Запуск з кореня проєкту:
    python scripts/generate_calibration.py --n 20
Дані еталонів і тесту НЕ чіпає.
"""
import argparse, csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vtest.config import DATA_DIR                                # noqa: E402
from vtest.browser import capture                                # noqa: E402
from vtest.variations import calibration_variation               # noqa: E402
from generate_samples import CONFIGS                             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    for cfg in CONFIGS:
        out_dir = DATA_DIR / "calibration" / cfg.key
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        print(f"== {cfg.key}")
        for i in range(args.n):
            css = calibration_variation(i, args.seed)
            capture(cfg, out_dir / f"cal_{i:03d}.png", extra_css=css)
            manifest.append([f"cal_{i:03d}.png", css.replace("\n", " ")])
        with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["file", "variation_css"])
            wr.writerows(manifest)
    print("Готово: калібрувальний набір створено.")


if __name__ == "__main__":
    main()