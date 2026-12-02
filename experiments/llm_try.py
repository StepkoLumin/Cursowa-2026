"""Спроба: показати LLM еталон і тестовий знімок та подивитися, що вона каже про дефекти.

Запуск з кореня проєкту (кілька знімків за раз):
    python experiments/llm_try.py form/chromium_1366x768 clean_00 button_hidden button_shift_4px
"""
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vtest import llm_client                              # noqa: E402
from vtest.pixel_diff import build_reference              # noqa: E402
from vtest.preprocess import normalize                    # noqa: E402

DATA = ROOT / __import__("os").environ.get("VT_DATA", "data")
CFG = sys.argv[1] if len(sys.argv) > 1 else "form/chromium_1366x768"
MUTS = sys.argv[2:] or ["clean_00", "button_hidden"]


def load(p):
    return normalize(cv2.imread(str(p)))


with open(DATA / "test" / "labels.csv", encoding="utf-8") as fh:
    labels = [r for r in csv.DictReader(fh) if r["config"] == CFG]

ref = build_reference([load(p) for p in sorted((DATA / "baselines" / CFG).glob("*.png"))])
print(f"Бекенд: {llm_client.BACKEND}, модель: {llm_client._model_name()}\n")

for mut in MUTS:
    # шукаємо за назвою зміни (button_hidden) або за частиною імені файлу (clean_00)
    row = next((r for r in labels if r["mutation"] == mut or f"__{mut}.png" in r["file"]), None)
    if row is None:
        print(f"[{mut}] не знайдено серед тестових знімків для {CFG}")
        continue
    claims, raw = llm_client.find_claims(ref, load(DATA / "test" / row["file"]))
    print(f"=== {mut}  (правильна відповідь: {row['label']}, тип: {row['defect_type']}) ===")
    if not claims:
        print("LLM: дефектів не знайдено" if raw.strip() else "LLM: порожня відповідь")
    for c in claims:
        cells = ", ".join(llm_client.cell_label(i) for i in c.cells) or "місце не вказано"
        print(f"LLM: [{c.defect_type}] комірки: {cells} | {c.description}")
    print()