"""Оцифрування зображення: сітка комірок -> вектор ознак для кожної комірки.

Очікується зображення у форматі BGR (так його читає cv2.imread), dtype uint8.
Вектор комірки (23 числа):
    0-2    середні B, G, R
    3-5    стандартні відхилення B, G, R
    6-13   гістограма яскравості (8 бінів, частка пікселів)
    14-21  гістограма відтінку Hue (8 бінів, частка пікселів; лише насичені пікселі)
    22     щільність країв (Canny)
"""
import cv2
import numpy as np
from .config import GRID

N_FEATURES = 23
HUE_MIN_SATURATION = 30   # у білих/сірих пікселів відтінок не має сенсу -> не рахуємо


def split_into_cells(img: np.ndarray, grid: tuple[int, int] = GRID) -> list[np.ndarray]:
    """Розрізати зображення на grid[0] x grid[1] комірок (порядок: рядок за рядком)."""
    h, w = img.shape[:2]
    cols, rows = grid
    cells = []
    for r in range(rows):
        for c in range(cols):
            cells.append(img[r * h // rows:(r + 1) * h // rows,
                             c * w // cols:(c + 1) * w // cols])
    return cells


def cell_features(cell: np.ndarray) -> np.ndarray:
    """Вектор з 23 ознак однієї комірки."""
    n_pixels = cell.shape[0] * cell.shape[1]

    mean = cell.reshape(-1, 3).mean(axis=0)                 # 3
    std = cell.reshape(-1, 3).std(axis=0)                   # 3

    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    brightness = np.histogram(gray, bins=8, range=(0, 256))[0] / n_pixels   # 8

    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
    saturated = hsv[..., 1] >= HUE_MIN_SATURATION
    hue = np.histogram(hsv[..., 0][saturated], bins=8, range=(0, 180))[0] / n_pixels   # 8

    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.array([(edges > 0).mean()])           # 1

    return np.concatenate([mean, std, brightness, hue, edge_density]).astype(np.float64)


def image_features(img: np.ndarray, grid: tuple[int, int] = GRID) -> np.ndarray:
    """Матриця ознак форми (n_cells, N_FEATURES)."""
    cells = split_into_cells(img, grid)
    return np.stack([cell_features(c) for c in cells])