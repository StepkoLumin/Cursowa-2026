"""Створення та читання еталонів: data/baselines/<page>/<browser>_<WxH>/*.png"""
from pathlib import Path
import numpy as np
from .config import RunConfig, BASELINES_DIR


def baseline_dir(cfg: RunConfig) -> Path:
    return BASELINES_DIR / cfg.key


def create_baselines(cfg: RunConfig, n: int = 20) -> list[Path]:
    """Зняти n еталонних скриншотів (кожен у новому запуску браузера).

    TODO: цикл по n викликів browser.capture(), зберегти як 000.png, 001.png...
    """
    raise NotImplementedError


def load_baselines(cfg: RunConfig) -> list[np.ndarray]:
    """Завантажити всі еталони конфігурації як масиви зображень.

    TODO: cv2.imread для кожного png у baseline_dir(cfg)
    """
    raise NotImplementedError
