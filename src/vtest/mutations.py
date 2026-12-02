"""Каталог візуальних змін. Кожна зміна - це CSS, який вноситься після завантаження сторінки.

kind = "defect" -> справжній дефект (позитивний клас)
kind = "ok"     -> допустима зміна, яка НЕ повинна спрацьовувати
Оригінальні значення сторінки: кнопка #submit має фон #d32f2f.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Mutation:
    name: str
    kind: str            # "defect" | "ok"
    defect_type: str     # missing | shifted | color | overlap | font_size | text_overflow | none
    selector: str        # який елемент змінюємо (для обчислення bbox мітки)
    css: str


MUTATIONS: list[Mutation] = [
    # --- очевидні дефекти ---
    Mutation("button_hidden", "defect", "missing", "#submit", "#submit { visibility: hidden; }"),
    Mutation("button_shift_25px", "defect", "shifted", "#submit", "#submit { position: relative; left: 25px; }"),
    Mutation("button_color_blue", "defect", "color", "#submit", "#submit { background: #1565c0; }"),
    Mutation("logo_overlaps_title", "defect", "overlap", "#logo", "#logo { position: relative; top: 120px; left: 40px; }"),
    Mutation("title_overflow", "defect", "text_overflow", "#title",
             "#title { font-size: 64px; white-space: nowrap; }"),
    Mutation("input_missing", "defect", "missing", "#email", "#email { visibility: hidden; }"),
    # --- тонкі дефекти (складні для k-NN) ---
    Mutation("button_shift_4px", "defect", "shifted", "#submit", "#submit { position: relative; left: 4px; }"),
    Mutation("title_font_30px", "defect", "font_size", "#title", "#title { font-size: 30px; }"),
    Mutation("button_color_lighter", "defect", "color", "#submit", "#submit { background: #e57373; }"),
    # --- допустимі зміни ---
    Mutation("ok_shift_1px", "ok", "none", "#submit", "#submit { position: relative; left: 1px; }"),
    Mutation("ok_color_tiny", "ok", "none", "#submit", "#submit { background: #d43030; }"),
    Mutation("ok_text_rendering", "ok", "none", "#title", "body { text-rendering: geometricPrecision; }"),
    Mutation("ok_subpixel_shift", "ok", "none", "#submit", "#submit { position: relative; left: 0.4px; }"),
]
