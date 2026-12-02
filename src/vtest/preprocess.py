"""Нормалізація зображень перед виділенням ознак."""
import cv2
import numpy as np


def normalize(img: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Привести зображення до uint8 BGR (3 канали); за потреби змінити розмір до size=(w, h).

    Скриншоти Playwright вже мають потрібний розмір, тому size за замовчуванням не задано.
    TODO (пізніше): маскування динамічних зон.
    """
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if size is not None and (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img.astype(np.uint8)