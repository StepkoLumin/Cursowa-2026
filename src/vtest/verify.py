"""Перевірка тверджень LLM за допомогою k-NN (серце вашої системи).

LLM називає комірки, де, на її думку, є дефект. k-NN вже порахував для кожної комірки
«відношення оцінка/поріг» (ratio): значення > 1 означає, що комірка вийшла за межі норми.
Твердження ПІДТВЕРДЖЕНО, якщо хоча б одна з названих комірок має ratio > 1, інакше ВІДХИЛЕНО
(галюцинація або допустима зміна). Твердження без вказаного місця підтвердити неможливо.
"""
from dataclasses import dataclass
import numpy as np
from .config import GRID
from .llm_client import Claim


@dataclass
class Verdict:
    claim: Claim
    score: float          # максимальне ratio по перевірених комірках
    tau: float            # поріг для ratio (завжди 1.0: ratio вже поділено на поріг комірки)
    confirmed: bool


def cells_for_bbox(bbox: tuple, image_size: tuple, grid: tuple = GRID) -> list[int]:
    """Індекси комірок сітки, що перетинаються з bbox = (x, y, w, h); image_size = (W, H)."""
    x, y, w, h = bbox
    W, H = image_size
    cols, rows = grid
    out = []
    for idx in range(cols * rows):
        r, c = divmod(idx, cols)
        x0, y0, x1, y1 = c * W // cols, r * H // rows, (c + 1) * W // cols, (r + 1) * H // rows
        if not (x + w <= x0 or x >= x1 or y + h <= y0 or y >= y1):
            out.append(idx)
    return out


def dilate_cells(cells: list[int], grid: tuple = GRID, radius: int = 1) -> list[int]:
    """Додати сусідні комірки (радіус 1 = ще й 8 сусідів). LLM вказує місце наближено."""
    cols, rows = grid
    result = set()
    for idx in cells:
        r, c = divmod(idx, cols)
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    result.add(rr * cols + cc)
    return sorted(result)


def verify_claims(claims: list[Claim], ratio: np.ndarray, dilate: int = 0,
                  grid: tuple = GRID) -> list[Verdict]:
    """Для кожного твердження взяти max(ratio) по його комірках (за потреби з сусідами)."""
    verdicts = []
    for c in claims:
        if not c.cells:
            verdicts.append(Verdict(c, 0.0, 1.0, False))     # місце не вказано
            continue
        cells = dilate_cells(c.cells, grid, dilate) if dilate > 0 else c.cells
        score = float(max(ratio[i] for i in cells))
        verdicts.append(Verdict(c, score, 1.0, score > 1.0))
    return verdicts


def final_verdict(verdicts: list[Verdict]) -> bool:
    """Є дефект, якщо підтверджено хоча б одне твердження."""
    return any(v.confirmed for v in verdicts)