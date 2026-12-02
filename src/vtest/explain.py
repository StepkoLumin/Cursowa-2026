"""Пояснювач на правилах (explainable AI без LLM).

Для кожної зв'язної області комірок, де k-NN виявив відхилення (ratio > 1), порівнюємо ОЧІКУВАНЕ
(еталонне зображення) і ФАКТИЧНЕ (поточний знімок) на рівні контурів (краї Canny) та кольору і за
простими правилами if-else визначаємо характер зміни:

  контури зникли, нових немає          -> missing  (елемент зник або став невидимим)
  контури з'явились, зниклих немає     -> added    (додано елемент або зайвий вміст)
  контури і зникли, і з'явились        -> layout   (змінилось розташування або розмір: зсув, розмір
                                                    шрифту, перекриття, переповнення тексту)
  контури ті самі, а колір змінився    -> color    (змінився колір або заливка)
  решта                                -> other

Зсув, зміну розміру, перекриття й переповнення за контурами розрізнити не вдається (їхні частки
зниклих/нових контурів перекриваються), тому їх об'єднано в категорію layout.
Пороги визначено на ВАЛІДАЦІЙНОМУ наборі (scripts/generate_validation.py) і заморожено до тесту.
"""
from collections import deque
from dataclasses import dataclass, field
import cv2
import numpy as np
from .config import GRID

CANNY = (100, 200)        # пороги Canny (як у features.py)
TOL_KERNEL = 5            # допуск ~2 px при зіставленні контурів
PX_DIFF = 25              # піксель вважається зміненим, якщо різниця в каналі > 25 (з 255)
E_MIN = 50                # найменша кількість зниклих+нових пікселів контурів для «геометрії/зникнення»
P_MIN = 100               # найменша кількість змінених пікселів для категорії color
SHARE = 0.9               # частка зниклих (або нових) контурів, щоб вважати зникнення (або додавання)

# відповідність типів дефектів у розмітці категоріям пояснювача (для оцінювання)
EXPECTED_CATEGORY = {"missing": "missing", "color": "color", "shifted": "layout", "font_size": "layout",
                     "overlap": "layout", "text_overflow": "layout"}
CATEGORIES = ["missing", "added", "layout", "color", "other"]


@dataclass
class Explanation:
    category: str
    cells: list[int]
    max_ratio: float
    text: str
    evidence: dict = field(default_factory=dict)


def cell_label(idx: int, grid=GRID) -> str:
    cols, _ = grid
    r, c = divmod(idx, cols)
    return f"{chr(65 + c)}{r + 1}"


def flagged_regions(ratio: np.ndarray, grid=GRID, threshold: float = 1.0) -> list[list[int]]:
    """Зв'язні області (8 сусідів) комірок, де ratio > threshold."""
    cols, rows = grid
    flagged = {i for i in range(cols * rows) if ratio[i] > threshold}
    regions, seen = [], set()
    for start in sorted(flagged):
        if start in seen:
            continue
        queue, comp = deque([start]), []
        seen.add(start)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            r, c = divmod(cur, cols)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    nxt = rr * cols + cc
                    if 0 <= rr < rows and 0 <= cc < cols and nxt in flagged and nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
        regions.append(sorted(comp))
    return regions


def _zone(cells: list[int], grid=GRID) -> str:
    labels = [cell_label(i, grid) for i in cells]
    return ", ".join(labels[:4]) + (f" та ще {len(labels) - 4}" if len(labels) > 4 else "")


def _mask(cells: list[int], h: int, w: int, grid=GRID) -> np.ndarray:
    cols, rows = grid
    mask = np.zeros((h, w), bool)
    for idx in cells:
        r, c = divmod(idx, cols)
        mask[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols] = True
    return mask


def _edges(img: np.ndarray) -> np.ndarray:
    return cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), *CANNY) > 0


def explain_region(cells: list[int], ref: np.ndarray, cur: np.ndarray, ratio: np.ndarray,
                   ref_edges: np.ndarray, cur_edges: np.ndarray, grid=GRID) -> Explanation:
    h, w = cur.shape[:2]
    mask = _mask(cells, h, w, grid)
    kernel = np.ones((TOL_KERNEL, TOL_KERNEL), np.uint8)
    lost = int((ref_edges & ~cv2.dilate(cur_edges.astype(np.uint8), kernel).astype(bool) & mask).sum())
    gain = int((cur_edges & ~cv2.dilate(ref_edges.astype(np.uint8), kernel).astype(bool) & mask).sum())
    diff = np.abs(cur.astype(np.int16) - ref.astype(np.int16)).max(axis=2)
    changed = (diff > PX_DIFF) & mask
    n_changed = int(changed.sum())
    dcol = float(np.linalg.norm(cur[changed].astype(float) - ref[changed].astype(float), axis=1).mean()) \
        if n_changed else 0.0
    total = lost + gain
    zone = _zone(cells, grid)
    ev = {"lost": lost, "gain": gain, "changed_px": n_changed, "color_change": round(dcol, 1)}

    if total >= E_MIN and lost / total >= SHARE:
        cat = "missing"
        text = (f"У зоні {zone} елемент зник або став невидимим: контури зникли ({lost} px), нових не з'явилось.")
    elif total >= E_MIN and gain / total >= SHARE:
        cat = "added"
        text = f"У зоні {zone} з'явились нові контури ({gain} px): додано елемент або зайвий вміст."
    elif total >= E_MIN:
        cat = "layout"
        text = (f"У зоні {zone} змінилось розташування або розмір елементів: контури зникли в одних місцях "
                f"({lost} px) і з'явились в інших ({gain} px).")
    elif n_changed >= P_MIN:
        cat = "color"
        text = (f"У зоні {zone} змінився колір або заливка: контури збереглись, але {n_changed} px змінили "
                f"колір (середня зміна {dcol:.0f} з 255).")
    else:
        cat = "other"
        text = f"У зоні {zone} є відхилення від еталона, яке не вдалося віднести до відомих типів."
    return Explanation(cat, cells, float(max(ratio[i] for i in cells)), text, ev)


def explain(ratio: np.ndarray, ref: np.ndarray, cur: np.ndarray, grid=GRID) -> list[Explanation]:
    """Пояснення для всіх виявлених областей, від найсильнішої. ref - еталонне зображення (медіана)."""
    regions = flagged_regions(ratio, grid)
    if not regions:
        return []
    ref_e, cur_e = _edges(ref), _edges(cur)
    result = [explain_region(c, ref, cur, ratio, ref_e, cur_e, grid) for c in regions]
    return sorted(result, key=lambda e: -e.max_ratio)
