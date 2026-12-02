"""Генерує еталони, калібрування й ТЕСТ для нових сторінок (каталог, стаття, панель) у ОКРЕМУ папку даних.

Спершу задайте папку даних (PowerShell):   $env:VT_DATA="data_final"
Запуск з кореня проєкту:
    python scripts/generate_pages.py                          # усі сторінки, Chromium і Firefox
    python scripts/generate_pages.py --pages catalog --browsers chromium
Тест на кожну конфігурацію: 10 чистих + дефекти + 4 допустимі зміни. Дефект, який не дає видимої зміни
на знімку (наприклад, елемент нижче першого екрана на мобільному), пропускається (перевірка якості даних,
незалежна від методів) і записується в skipped.csv.
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vtest.config import RunConfig, BASELINES_DIR, DATA_DIR                    # noqa: E402
from vtest.browser import capture                                               # noqa: E402
from vtest.pages import PAGES, baseline_css, calibration_css, ok_changes, state_css   # noqa: E402
from generate_samples import union                                              # noqa: E402

VIEWPORTS = [(1366, 768), (375, 667)]
MIN_VISIBLE_PX = 40          # дефект має змінити щонайменше стільки пікселів (різниця > 25)
HEADER = ["file", "config", "label", "defect_type", "mutation", "x", "y", "w", "h"]


def join(*parts):
    return "\n".join(p for p in parts if p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", nargs="*", default=list(PAGES))
    ap.add_argument("--browsers", nargs="*", default=["chromium", "firefox"])
    ap.add_argument("--baselines", type=int, default=20)
    ap.add_argument("--calibration", type=int, default=20)
    ap.add_argument("--clean", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="дозволити запис у папку data")
    args = ap.parse_args()

    if DATA_DIR.resolve() == (ROOT / "data").resolve() and not args.force:
        sys.exit('Задайте окрему папку даних перед запуском (PowerShell): $env:VT_DATA="data_final"')

    tdir = DATA_DIR / "test"
    tdir.mkdir(parents=True, exist_ok=True)
    qc_dir = tdir / "_qc"
    new_rows, skipped = [], []

    for page in args.pages:
        spec = PAGES[page]
        url = (ROOT / "test_app" / spec.file).as_uri()
        two = bool(spec.two_state_css)
        for browser in args.browsers:
            for vp in VIEWPORTS:
                cfg = RunConfig(page, url, browser, vp)
                tag = cfg.key.replace("/", "_")
                print(f"== {cfg.key}")
                for i in range(args.baselines):
                    capture(cfg, BASELINES_DIR / cfg.key / f"{i:03d}.png",
                            extra_css=join(state_css(spec, i), baseline_css(spec, i)))
                for i in range(args.calibration):
                    capture(cfg, DATA_DIR / "calibration" / cfg.key / f"cal_{i:03d}.png",
                            extra_css=join(state_css(spec, i), calibration_css(spec, i)))

                refs = {}                                   # чисті знімки для перевірки видимості дефектів
                for st in ((0, 1) if two else (0,)):
                    p = qc_dir / f"{tag}_state{st}.png"
                    capture(cfg, p, extra_css=spec.two_state_css if st else None)
                    refs[st] = cv2.imread(str(p))

                for j in range(args.clean):
                    f = tdir / f"{tag}__clean_{j:02d}.png"
                    capture(cfg, f, extra_css=state_css(spec, j) or None)
                    new_rows.append([f.name, cfg.key, "ok", "none", "clean", "", "", "", ""])

                for k, m in enumerate(spec.defects):
                    st = k % 2 if two else 0
                    f = tdir / f"{tag}__{m.name}.png"
                    try:
                        info = capture(cfg, f, extra_css=join(m.css, spec.two_state_css if st else ""),
                                       track_selector=m.selector)
                    except Exception as e:                   # noqa: BLE001
                        skipped.append([cfg.key, m.name, f"помилка: {type(e).__name__}"])
                        f.unlink(missing_ok=True)
                        continue
                    img = cv2.imread(str(f))
                    changed = int((np.abs(img.astype(np.int16) - refs[st].astype(np.int16)).max(axis=2) > 25).sum())
                    if changed < MIN_VISIBLE_PX:
                        skipped.append([cfg.key, m.name, f"змінено лише {changed} px"])
                        f.unlink(missing_ok=True)
                        continue
                    new_rows.append([f.name, cfg.key, m.kind, m.defect_type, m.name,
                                     *union(info["before"], info["after"])])

                for k, m in enumerate(ok_changes(spec)):
                    st = (k + 1) % 2 if two else 0
                    f = tdir / f"{tag}__{m.name}.png"
                    capture(cfg, f, extra_css=join(m.css, spec.two_state_css if st else ""))
                    new_rows.append([f.name, cfg.key, m.kind, m.defect_type, m.name, "", "", "", ""])

    shutil.rmtree(qc_dir, ignore_errors=True)

    # злиття з наявними мітками (перезаписуємо лише згенеровані сторінки)
    old = []
    lab = tdir / "labels.csv"
    if lab.exists():
        with open(lab, encoding="utf-8") as fh:
            old = [r for r in csv.reader(fh)][1:]
    keep = [r for r in old if r[1].split("/")[0] not in args.pages]
    with open(lab, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(HEADER)
        wr.writerows(keep + new_rows)
    with open(tdir / "skipped.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["config", "mutation", "reason"])
        wr.writerows(skipped)

    n_def = sum(r[2] == "defect" for r in new_rows)
    print(f"\nГотово: {len(new_rows)} тестових знімків ({n_def} з дефектом), пропущено дефектів: {len(skipped)}")
    print(f"Мітки: {lab};  пропущені: {tdir / 'skipped.csv'}")


if __name__ == "__main__":
    main()