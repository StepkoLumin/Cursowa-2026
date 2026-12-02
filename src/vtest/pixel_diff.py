"""Підхід A (базова лінія): піксельна різниця з еталонним зображенням.

Еталон = медіана всіх еталонних знімків (медіана гасить випадковий шум окремих знімків).
Оцінка = частка пікселів, у яких різниця хоча б в одному каналі перевищує PIXEL_TOL.
Поріг на оцінку береться лише з калібрувальних ДОПУСТИМИХ змін (без дефектів і без тесту).
"""
import numpy as np

PIXEL_TOL = 25   # допуск на піксель (0-255). Фіксований; за потреби обґрунтуйте/змініть у записці


def build_reference(baselines: list[np.ndarray]) -> np.ndarray:
    """Медіанне зображення за всіма еталонами."""
    return np.median(np.stack(baselines), axis=0).astype(np.uint8)


def pixel_score(img: np.ndarray, reference: np.ndarray, tol: int = PIXEL_TOL) -> float:
    """Частка пікселів, що відрізняються від еталона більше ніж на tol."""
    diff = np.abs(img.astype(np.int16) - reference.astype(np.int16)).max(axis=2)
    return float((diff > tol).mean())


def calibrate_threshold(calibration_scores: list[float], margin: float = 1.2, floor: float = 1e-5) -> float:
    """Поріг = максимальна оцінка на допустимих калібрувальних змінах x запас."""
    return max(max(calibration_scores) * margin, floor)


def pixel_diff_verdict(img: np.ndarray, reference: np.ndarray, threshold: float) -> tuple[bool, float]:
    """Повернути (є_дефект, оцінка)."""
    score = pixel_score(img, reference)
    return score > threshold, score

def build_references(baselines: list[np.ndarray], config: str) -> list[np.ndarray]:
    """Створити медіанні еталони без змішування різних станів dashboard.

    generate_pages.py створює dashboard по черзі в стані 0/1:
    000.png = state0, 001.png = state1, 002.png = state0, ...
    Для решти сторінок залишається один еталон.
    """
    if not baselines:
        raise ValueError(f"Немає еталонних знімків для конфігурації {config}")
    if config.split("/", 1)[0] == "dashboard":
        if len(baselines) < 2:
            raise ValueError("Для dashboard потрібно принаймні 2 еталони (стани 0 і 1)")
        return [build_reference(baselines[::2]), build_reference(baselines[1::2])]
    return [build_reference(baselines)]


def closest_reference(img: np.ndarray, references: list[np.ndarray]) -> tuple[np.ndarray, float, int]:
    """Повернути відповідний еталон, мінімальну частку змінених пікселів та індекс стану."""
    if not references:
        raise ValueError("Список еталонів порожній")
    scores = [pixel_score(img, ref) for ref in references]
    index = int(np.argmin(scores))
    return references[index], scores[index], index
