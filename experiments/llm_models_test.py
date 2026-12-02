"""Перевіряє, які моделі Gemini (pro та flash) реально відповідають з вашим ключем.

Запуск з кореня проєкту:   python experiments/llm_models_test.py
Перед цим (PowerShell):    $env:GEMINI_API_KEY="ваш_ключ"
Робить по одному крихітному запиту на модель (пауза 4 с), тож квоти майже не витрачає.
"""
import os
import sys
import time

if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
    sys.exit("Не знайдено змінну GEMINI_API_KEY. У PowerShell: $env:GEMINI_API_KEY=\"ваш_ключ\"")

from google import genai  # noqa: E402

EXCLUDE = ("tts", "image", "audio", "live", "native", "embedding", "omni", "robotics", "computer-use")

client = genai.Client()
names = sorted({m.name.replace("models/", "") for m in client.models.list()})
cands = [n for n in names
         if n.startswith("gemini") and ("pro" in n or "flash" in n) and not any(x in n for x in EXCLUDE)]

print(f"Перевіряю {len(cands)} моделей:\n")
for n in cands:
    time.sleep(4)
    try:
        client.models.generate_content(model=n, contents="Відповідай одним словом: ок?")
        print(f"OK       {n}")
    except Exception as e:  # noqa: BLE001
        msg = " ".join(str(e).split())
        print(f"ПОМИЛКА  {n}: {msg[:110]}")
print("\nЗадайте найкращу з тих, що 'OK':  $env:GEMINI_MODEL=\"назва\"")