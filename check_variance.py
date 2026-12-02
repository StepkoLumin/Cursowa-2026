"""Перевірка: наскільки різняться між собою еталонні знімки однієї конфігурації."""
import glob
import cv2
import numpy as np

CONFIGS = ["chromium_1366x768", "chromium_375x667"]

for conf in CONFIGS:
    files = sorted(glob.glob(f"data/baselines/form/{conf}/*.png"))
    print(f"\n== {conf}: знайдено еталонів: {len(files)}")
    if len(files) < 2:
        print("Замало файлів. Запустіть generate_samples.py.")
        continue
    imgs = [cv2.imread(f) for f in files]
    for i in range(1, len(imgs)):
        diff = np.abs(imgs[0].astype(int) - imgs[i].astype(int))
        changed = int((diff.sum(axis=2) > 0).sum())
        print(f"{files[i]}: макс. різниця = {diff.max()}, змінених пікселів = {changed}")