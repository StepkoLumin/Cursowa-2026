"""ВАЛІДАЦІЙНІ дефекти: інші елементи та величини, ніж у тестових (mutations.py).
Призначення: налаштувати пороги пояснювача правил (explain.py), не торкаючись тестового набору.
Лише для десктопного вікна (на мобільному частина елементів нижче першого екрана)."""
from .mutations import Mutation

VAL_MUTATIONS: list[Mutation] = [
    # зникнення
    Mutation("card2_hidden", "defect", "missing", "#card-2", "#card-2 { visibility: hidden; }"),
    Mutation("badge_hidden", "defect", "missing", "#badge", "#badge { visibility: hidden; }"),
    Mutation("nav_catalog_hidden", "defect", "missing", "#nav-catalog", "#nav-catalog { visibility: hidden; }"),
    Mutation("password_hidden", "defect", "missing", "#password", "#password { visibility: hidden; }"),
    # колір
    Mutation("badge_green", "defect", "color", "#badge", "#badge { background: #2e7d32; }"),
    Mutation("card3_red", "defect", "color", "#card-3", "#card-3 { background: rgba(211,47,47,.55); }"),
    Mutation("submit_green", "defect", "color", "#submit", "#submit { background: #2e7d32; }"),
    Mutation("stat_blue", "defect", "color", "#stat-1", "#stat-1 strong { color: #42a5f5; }"),
    # зсув
    Mutation("stat1_shift_15px", "defect", "shifted", "#stat-1", "#stat-1 { position: relative; left: 15px; }"),
    Mutation("name_shift_12px", "defect", "shifted", "#name", "#name { position: relative; left: 12px; }"),
    Mutation("card3_down_20px", "defect", "shifted", "#card-3", "#card-3 { position: relative; top: 20px; }"),
    Mutation("title_shift_10px", "defect", "shifted", "#title", "#title { position: relative; left: 10px; }"),
    # розмір шрифту
    Mutation("hint_font_18", "defect", "font_size", "#hint", "#hint { font-size: 18px; }"),
    Mutation("lead_font_21", "defect", "font_size", ".lead", ".lead { font-size: 21px; }"),
    # перекриття
    Mutation("badge_over_heading", "defect", "overlap", "#badge", "#badge { position: relative; top: 45px; left: 30px; }"),
    Mutation("card1_over_card2", "defect", "overlap", "#card-1", "#card-1 { position: relative; left: 90px; }"),
    # переповнення тексту
    Mutation("lead_nowrap", "defect", "text_overflow", ".lead", ".lead { white-space: nowrap; }"),
    Mutation("hint_overflow", "defect", "text_overflow", "#hint", "#hint { font-size: 30px; white-space: nowrap; }"),
]
