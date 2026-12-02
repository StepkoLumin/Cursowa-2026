"""Попередня перевірка: чи відрізняються дефекти від шуму еталонів на рівні КОМІРОК сітки.

Для кожної комірки рахуємо середній колір (R, G, B) - це лише одна з майбутніх ознак.
Запуск:  python check_cells.py [chromium_1366x768 | chromium_375x667]
"""
import glob
import sys
import cv2
import numpy as np

GRID = (8, 6)  # колонок x рядків
CONFIG = sys.argv[1] if len(sys.argv) > 1 else "chromium_1366x768"
NAMES = [
    "clean_00", "clean_01",
    "ok_subpixel_shift", "ok_shift_1px", "ok_color_tiny", "ok_text_rendering",
    "button_hidden", "button_shift_25px", "button_color_blue", "logo_overlaps_title",
    "title_overflow", "input_missing",
    "button_shift_4px", "title_font_30px", "button_color_lighter",
]


def cell_means(img):
    h, w = img.shape[:2]
    cols, rows = GRID
    out = []
    for r in range(rows):
        for c in range(cols):
            cell = img[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
            out.append(cell.mean(axis=(0, 1)))
    return np.array(out)          # (n_cells, 3)


ref_files = sorted(glob.glob(f"data/baselines/form/{CONFIG}/*.png"))
refs = np.stack([cell_means(cv2.imread(f)) for f in ref_files])   # (n_refs, n_cells, 3)
mean = refs.mean(axis=0)
noise = np.abs(refs - mean).max(axis=(0, 2))                       # шум для кожної комірки
print(f"{CONFIG}: еталонів = {len(ref_files)}")
print(f"Шум еталонів на рівні комірок: макс = {noise.max():.2f}, середній = {noise.mean():.2f} (шкала 0-255)\n")
print(f"{'знімок':24s} {'макс. відхилення':>17s} {'комірка':>8s} {'у скільки разів > шуму':>24s}")

for name in NAMES:
    files = glob.glob(f"data/test/form_{CONFIG}__{name}.png")
    if not files:
        print(f"{name:24s} (файл не знайдено)")
        continue
    d = np.abs(cell_means(cv2.imread(files[0])) - mean).max(axis=1)
    worst = int(d.argmax())
    ratio = d.max() / max(noise.max(), 0.01)
    print(f"{name:24s} {d.max():17.2f} {worst:8d} {ratio:24.1f}")