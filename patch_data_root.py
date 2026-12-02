"""Одноразова латка: дозволяє змінювати папку даних змінною середовища VT_DATA (за замовчуванням data).
Після неї усі скрипти працюють з окремим набором, наприклад:  $env:VT_DATA="data_final"
Запуск з кореня проєкту:   python patch_data_root.py     (повторний запуск безпечний)
"""
from pathlib import Path

ENV = '__import__("os").environ.get("VT_DATA", "data")'
RULES = [
    ('DATA = ROOT / "data"', f"DATA = ROOT / {ENV}"),
    ('RES = ROOT / "data" / "results"', f'RES = ROOT / {ENV} / "results"'),
    ('DATA_DIR = Path("data")', f"DATA_DIR = Path({ENV})"),
]
changed = []
for p in list(Path("experiments").glob("*.py")) + [Path("src/vtest/config.py")]:
    if not p.exists():
        continue
    s = p.read_text(encoding="utf-8")
    orig = s
    for old, new in RULES:
        s = s.replace(old, new)
    if s != orig:
        p.write_text(s, encoding="utf-8")
        changed.append(str(p))
print("Змінено файлів:", len(changed))
for c in changed:
    print("  ", c)