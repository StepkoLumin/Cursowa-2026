"""Опис нових сторінок для ОСТАТОЧНОГО (замороженого) тесту: каталог, стаття, панель із двома станами.

Для кожної сторінки: 9 дефектів (по 2 зникнення, колір, зсув; по 1 розмір шрифту, перекриття,
переповнення), 4 допустимі зміни, елементи для підпіксельних варіацій еталонів і (для панелі) другий
допустимий стан. Величини варіацій такі самі, як для першої сторінки (variations.py):
  еталони      зсув 0 / 0.1 / 0.2 px, text-rendering auto|optimizeLegibility, колір трохи темніше
  калібрування зсув 0.3 / 0.5 / 0.7 px, колір трохи світліше в одному каналі (+1, +2)
  тест (ok)    зсув 1 і 0.4 px, geometricPrecision, колір +1 в усіх каналах
"""
import random
import zlib
from dataclasses import dataclass, field

from .mutations import Mutation


@dataclass(frozen=True)
class PageSpec:
    name: str
    file: str
    shift_targets: list = field(default_factory=list)   # елементи для підпіксельних зсувів в еталонах
    color_target: str = ""                              # елемент із суцільним фоном для варіацій кольору
    color_base: tuple = (0, 0, 0)                       # його базовий колір (r, g, b)
    defects: list = field(default_factory=list)
    two_state_css: str = ""                             # CSS другого допустимого стану ("" = стан один)


def _d(name, typ, sel, css):
    return Mutation(name, "defect", typ, sel, css)


CATALOG = PageSpec(
    name="catalog", file="catalog.html",
    shift_targets=["#cart", "#title", "#p1 .buy", "#chip-2"],
    color_target="#cart", color_base=(47, 107, 255),
    defects=[
        _d("cart_hidden", "missing", "#cart", "#cart { visibility: hidden; }"),
        _d("buy_p3_hidden", "missing", "#p3 .buy", "#p3 .buy { visibility: hidden; }"),
        _d("chip_green", "color", "#chip-1", "#chip-1 { background: #2e7d32; border-color: #2e7d32; }"),
        _d("pic_p2_red", "color", "#p2 .pic", "#p2 .pic { background: #e53935 !important; }"),
        _d("title_shift_22px", "shifted", "#title", "#title { position: relative; left: 22px; }"),
        _d("buy_p1_shift_6px", "shifted", "#p1 .buy", "#p1 .buy { position: relative; left: 6px; }"),
        _d("price_p4_font_20", "font_size", "#p4 .price", "#p4 .price { font-size: 20px; }"),
        _d("card_p5_over_p6", "overlap", "#p5", "#p5 { position: relative; left: 60px; }"),
        _d("name_p7_overflow", "text_overflow", "#p7 h3", "#p7 h3 { white-space: nowrap; font-size: 22px; }"),
    ])

ARTICLE = PageSpec(
    name="article", file="article.html",
    shift_targets=["#title", "#meta", "#h2a", "#share"],
    color_target="#logo", color_base=(194, 118, 58),
    defects=[
        _d("lead_hidden", "missing", "#lead", "#lead { visibility: hidden; }"),
        _d("image_hidden", "missing", "#img1", "#img1 { visibility: hidden; }"),
        _d("title_red", "color", "#title", "#title { color: #c62828; }"),
        _d("quote_red", "color", "#quote", "#quote { color: #c62828; border-left-color: #c62828; }"),
        _d("meta_shift_20px", "shifted", "#meta", "#meta { position: relative; left: 20px; }"),
        _d("h2_shift_8px", "shifted", "#h2a", "#h2a { position: relative; left: 8px; }"),
        _d("lead_font_23", "font_size", "#lead", "#lead { font-size: 23px; }"),
        _d("quote_over_text", "overlap", "#quote", "#quote { position: relative; top: -40px; }"),
        _d("title_overflow", "text_overflow", "#title", "#title { white-space: nowrap; font-size: 44px; }"),
    ])

DASHBOARD = PageSpec(
    name="dashboard", file="dashboard.html",
    shift_targets=["#title", "#k1", "#promo-btn", "#avatar"],
    color_target="#avatar", color_base=(255, 183, 77),
    two_state_css="#promo { display: none; }",          # другий допустимий стан: банер приховано
    defects=[
        _d("kpi2_hidden", "missing", "#k2", "#k2 { visibility: hidden; }"),
        _d("chart_hidden", "missing", "#chart", "#chart { visibility: hidden; }"),
        _d("kpi1_dark_red", "color", "#k1", "#k1 { background: #7f1d1d; }"),
        _d("bars_orange", "color", "#chart", "#chart i { background: #f59e0b; }"),
        _d("title_shift_24px", "shifted", "#title", "#title { position: relative; left: 24px; }"),
        _d("kpi3_shift_8px", "shifted", "#k3", "#k3 { position: relative; top: 8px; }"),
        _d("kpi1_value_font_32", "font_size", "#k1 b", "#k1 b { font-size: 32px; }"),
        _d("kpi2_over_kpi3", "overlap", "#k2", "#k2 { position: relative; left: 70px; }"),
        _d("title_overflow", "text_overflow", "#title", "#title { white-space: nowrap; font-size: 40px; }"),
    ])

PAGES = {p.name: p for p in (CATALOG, ARTICLE, DASHBOARD)}


def _rng(spec, i, seed):
    return random.Random(seed * 1000 + i + zlib.crc32(spec.name.encode()) % 100000)


def state_css(spec, i):
    """Другий допустимий стан застосовується до кожного непарного знімка (якщо він є)."""
    return spec.two_state_css if spec.two_state_css and i % 2 == 1 else ""


def baseline_css(spec, i, seed=42):
    """Дрібні допустимі варіації для еталона номер i."""
    rng = _rng(spec, i, seed)
    rules = []
    for sel in spec.shift_targets:
        dx, dy = rng.choice([0, 0.1, 0.2]), rng.choice([0, 0.1])
        if dx or dy:
            rules.append(f"{sel} {{ transform: translate({dx}px, {dy}px); }}")
    rules.append(f"body {{ text-rendering: {rng.choice(['auto', 'optimizeLegibility'])}; }}")
    r, g, b = spec.color_base
    dr, dg, db = rng.choice([0, 1, 2]), rng.choice([0, 1]), rng.choice([0, 1])
    rules.append(f"{spec.color_target} {{ background: rgb({max(r - dr, 0)}, {max(g - dg, 0)}, {max(b - db, 0)}); }}")
    return "\n".join(rules)


def calibration_css(spec, i, seed=7):
    """Свіжі допустимі варіації для калібрування (інші значення, ніж в еталонах і тесті)."""
    rng = _rng(spec, i, seed)
    rules = []
    for sel in spec.shift_targets:
        dx, dy = rng.choice([0, 0.3, 0.5, 0.7]), rng.choice([0, 0.3])
        if dx or dy:
            rules.append(f"{sel} {{ transform: translate({dx}px, {dy}px); }}")
    rules.append(f"body {{ text-rendering: {rng.choice(['auto', 'optimizeLegibility'])}; }}")
    rgb = list(spec.color_base)
    ch = max(range(3), key=lambda c: 255 - rgb[c])          # канал із найбільшим запасом до 255
    rgb[ch] = min(rgb[ch] + rng.choice([1, 2]), 255)
    rules.append(f"{spec.color_target} {{ background: rgb({rgb[0]}, {rgb[1]}, {rgb[2]}); }}")
    return "\n".join(rules)


def ok_changes(spec):
    """Чотири допустимі зміни для тесту (мають НЕ спрацьовувати)."""
    r, g, b = spec.color_base
    tiny = f"rgb({min(r + 1, 255)}, {min(g + 1, 255)}, {min(b + 1, 255)})"
    t = spec.color_target
    return [
        Mutation("ok_shift_1px", "ok", "none", t, f"{t} {{ position: relative; left: 1px; }}"),
        Mutation("ok_color_tiny", "ok", "none", t, f"{t} {{ background: {tiny}; }}"),
        Mutation("ok_text_rendering", "ok", "none", spec.shift_targets[0],
                 "body { text-rendering: geometricPrecision; }"),
        Mutation("ok_subpixel_shift", "ok", "none", t, f"{t} {{ position: relative; left: 0.4px; }}"),
    ]