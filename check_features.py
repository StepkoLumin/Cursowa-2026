"""Перевірка features.py: форма, відсутність NaN, і де саме знімок із дефектом відрізняється від норми.

Запуск:  python check_features.py [chromium_1366x768 | chromium_375x667]
(Стандартизація тут тимчасова, лише для перегляду; остаточну зробите в knn.py.)
"""
import glob
import sys
import cv2
import numpy as np

sys.path.insert(0, "src")
from vtest.features import image_features, N_FEATURES      # noqa: E402
from vtest.preprocess import normalize                      # noqa: E402

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "chromium_1366x768"
SHOW = ["clean_00", "ok_shift_1px", "ok_color_tiny", "button_hidden", "button_shift_4px", "title_font_30px"]


def feats(path):
    return image_features(normalize(cv2.imread(path)))


ref_files = sorted(glob.glob(f"data/baselines/form/{CONFIG}/*.png"))
refs = np.stack([feats(f) for f in ref_files])           # (n_refs, n_cells, n_features)
print(f"Форма еталонів: {refs.shape}  (очікується (n, 48, {N_FEATURES}))")
print(f"NaN у ознаках: {bool(np.isnan(refs).any())}")

mean = refs.mean(axis=0)
std = refs.std(axis=0)
floor = 0.01 * (np.abs(mean) + 1)          # тимчасова нижня межа для std
scale = np.maximum(std, floor)
print(f"Cередня кількість комірок, де std = 0 для певної ознаки: {(std == 0).mean():.0%}\n")

noise = (np.linalg.norm((refs - mean) / scale, axis=2)).max()
print(f"Макс. відстань еталона до середнього (стандартизована): {noise:.2f}\n")
print(f"{'знімок':22s} {'макс. відстань':>15s} {'топ-3 комірки':>16s}")
for name in SHOW:
    files = glob.glob(f"data/test/form_{CONFIG}__{name}.png")
    if not files:
        continue
    dist = np.linalg.norm((feats(files[0]) - mean) / scale, axis=1)    # по кожній комірці
    top = np.argsort(dist)[::-1][:3]
    print(f"{name:22s} {dist.max():15.2f} {str(list(map(int, top))):>16s}")