"""Контрольовані варіації ДЛЯ ЕТАЛОНІВ: імітують природний шум рендерингу.

ВАЖЛИВО (захист від витоку даних): значення тут мають відрізнятися від допустимих
змін у тестовому наборі (mutations.py, kind="ok"):
    еталони:  зсув 0 / 0.1 / 0.2 px, text-rendering auto|optimizeLegibility,
              колір кнопки на 0..-2 (R) та 0..-1 (G, B) від #d32f2f  (трохи ТЕМНІШЕ)
    тест ok:  зсув 0.4 px та 1 px, text-rendering geometricPrecision,
              колір #d43030 (трохи СВІТЛІШЕ)
"""
import random

SHIFT_TARGETS = ["#submit", "#title", "#card-1", "#stat-1"]
TEXT_RENDERING = ["auto", "optimizeLegibility"]
BASE_BG = (211, 47, 47)   # #d32f2f - оригінальний колір кнопки


def baseline_variation(index: int, seed: int = 42) -> str:
    """CSS допустимої варіації для еталона з номером index (однаковий при тому ж seed)."""
    rng = random.Random(seed * 1000 + index)
    rules = []

    for sel in SHIFT_TARGETS:
        dx = rng.choice([0, 0.1, 0.2])
        dy = rng.choice([0, 0.1])
        if dx or dy:
            rules.append(f"{sel} {{ transform: translate({dx}px, {dy}px); }}")

    rules.append(f"body {{ text-rendering: {rng.choice(TEXT_RENDERING)}; }}")

    r, g, b = BASE_BG
    dr, dg, db = rng.choice([0, -1, -2]), rng.choice([0, -1]), rng.choice([0, -1])
    rules.append(f"#submit {{ background: rgb({r + dr}, {g + dg}, {b + db}); }}")

    return "\n".join(rules)


# ---------------------------------------------------------------------------
# КАЛІБРУВАЛЬНИЙ набір: свіжі допустимі зміни, відмінні і від еталонів, і від тесту.
# Використовується ЛИШЕ для вибору порогів. Значення навмисно інші:
#   зсув 0.3 / 0.5 / 0.7 px; колір кнопки СВІТЛІШЕ лише за червоним каналом (+1, +2)
# (у тесті ok: зсув 0.4 та 1 px, колір (+1, +1, +1) - збігів немає)
# ---------------------------------------------------------------------------
def calibration_variation(index: int, seed: int = 7) -> str:
    rng = random.Random(seed * 1000 + index)
    rules = []
    for sel in SHIFT_TARGETS:
        dx = rng.choice([0, 0.3, 0.5, 0.7])
        dy = rng.choice([0, 0.3])
        if dx or dy:
            rules.append(f"{sel} {{ transform: translate({dx}px, {dy}px); }}")
    rules.append(f"body {{ text-rendering: {rng.choice(TEXT_RENDERING)}; }}")
    r, g, b = BASE_BG
    rules.append(f"#submit {{ background: rgb({r + rng.choice([1, 2])}, {g}, {b}); }}")
    return "\n".join(rules)