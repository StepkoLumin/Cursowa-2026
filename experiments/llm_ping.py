"""Перевірка, що ключ Gemini працює, і які моделі доступні.

Запуск з кореня проєкту:   python experiments/llm_ping.py
Перед цим (PowerShell):    $env:GEMINI_API_KEY="ваш_ключ"
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from vtest import llm_client  # noqa: E402

if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
    sys.exit("Не знайдено змінну GEMINI_API_KEY. У PowerShell: $env:GEMINI_API_KEY=\"ваш_ключ\"")

from google import genai  # noqa: E402

client = genai.Client()
print("Моделі Gemini, доступні вашому ключу (з 'flash'):")
try:
    for m in client.models.list():
        if "flash" in m.name:
            print("  ", m.name.replace("models/", ""))
except Exception as e:  # noqa: BLE001
    print("Не вдалося отримати список моделей:", type(e).__name__, str(e)[:200])

print(f"\nПробний запит до моделі {llm_client.GEMINI_MODEL} ...")
try:
    r = client.models.generate_content(model=llm_client.GEMINI_MODEL, contents="Відповідай одним словом: ок?")
    print("Відповідь:", r.text)
    print("Усе працює.")
except Exception as e:  # noqa: BLE001
    print("ПОМИЛКА:", type(e).__name__, str(e)[:300])
    print("Якщо це 'model not found', виберіть назву зі списку вище і задайте:")
    print('   $env:GEMINI_MODEL="назва_моделі"')