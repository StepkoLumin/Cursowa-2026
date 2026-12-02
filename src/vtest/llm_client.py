"""LLM: висуває гіпотези про баги («ось тут дефект»). Рішення pass/fail НЕ приймає:
твердження перевіряє k-NN (див. verify.py).

Як LLM вказує місце: на обидва знімки (еталон і поточний) накладається тонка сітка з підписами
комірок (колонки A-H, рядки 1-6, наприклад "B3"). Модель називає підписи, а ми переводимо їх
в індекси комірок, які розуміє k-NN.

Налаштування через змінні середовища (PowerShell: $env:ІМ'Я="значення"):
    LLM_BACKEND       gemini (за замовчуванням) | ollama
    GEMINI_API_KEY    ключ з Google AI Studio (НЕ вписуйте його в код)
    GEMINI_MODEL      назва моделі (за замовчуванням gemini-3.5-flash; якщо "model not found",
                      подивіться актуальну назву скриптом experiments/llm_ping.py)
    OLLAMA_MODEL      для локального варіанта (за замовчуванням qwen3-vl:8b)
    LLM_MIN_INTERVAL  мінімальна пауза між запитами, с (5 для gemini, 0 для ollama)
    LLM_MAX_WIDTH     максимальна ширина зображень для моделі (за замовчуванням 1280)

Кожна відповідь зберігається в data/llm_cache/, тому експеримент можна повторити без нових
викликів моделі (і результат не залежить від того, що провайдер змінить модель пізніше).
"""
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import GRID

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "llm_cache"

BACKEND = os.environ.get("LLM_BACKEND", "gemini")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3-vl:8b")
MIN_INTERVAL = float(os.environ.get("LLM_MIN_INTERVAL", "5" if BACKEND == "gemini" else "0"))
MAX_WIDTH = int(os.environ.get("LLM_MAX_WIDTH", "1280"))   # ширші знімки зменшуємо (економія токенів)

ALLOWED_TYPES = {"missing", "shifted", "color", "overlap", "font_size", "text_overflow", "other"}
_last_call = 0.0
LAST_LATENCY = None     # час останньої відповіді моделі, с (None, якщо взято з кешу без заміру)


@dataclass
class Claim:
    """Одне твердження LLM про дефект."""
    element: str | None      # селектор елемента (зараз не використовується)
    cells: list[int] | None  # індекси комірок сітки (порожній список = місце не вказано)
    defect_type: str         # missing | shifted | color | overlap | font_size | text_overflow | other
    description: str


# ---------------------------------------------------------------- сітка та підписи комірок
def cell_label(idx: int, grid: tuple[int, int] = GRID) -> str:
    """Індекс комірки -> підпис ("B3"): літера = колонка, число = рядок (з 1)."""
    cols, _ = grid
    r, c = divmod(idx, cols)
    return f"{chr(65 + c)}{r + 1}"


def label_to_index(label: str, grid: tuple[int, int] = GRID) -> int | None:
    """Підпис ("B3") -> індекс комірки; None, якщо підпис некоректний."""
    cols, rows = grid
    m = re.fullmatch(r"([A-Za-z])(\d{1,2})", str(label).strip())
    if not m:
        return None
    c, r = ord(m.group(1).upper()) - 65, int(m.group(2)) - 1
    if 0 <= c < cols and 0 <= r < rows:
        return r * cols + c
    return None


def draw_grid(img: np.ndarray, grid: tuple[int, int] = GRID) -> np.ndarray:
    """Накласти напівпрозору сітку з підписами комірок (на копії зображення)."""
    h, w = img.shape[:2]
    cols, rows = grid
    out = img.copy()
    overlay = img.copy()
    for c in range(1, cols):
        cv2.line(overlay, (c * w // cols, 0), (c * w // cols, h), (255, 0, 255), 1)
    for r in range(1, rows):
        cv2.line(overlay, (0, r * h // rows), (w, r * h // rows), (255, 0, 255), 1)
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    scale = max(0.45, h / 1400)
    for idx in range(cols * rows):
        r, c = divmod(idx, cols)
        pos = (c * w // cols + 4, r * h // rows + int(22 * scale / 0.5 * 0.5) + 6)
        text = cell_label(idx, grid)
        cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 0, 255), 1, cv2.LINE_AA)
    return out


def prepare_image(img: np.ndarray, grid: tuple[int, int] = GRID) -> bytes:
    """Сітка + (за потреби) зменшення + PNG-байти."""
    out = draw_grid(img, grid)
    h, w = out.shape[:2]
    if w > MAX_WIDTH:
        out = cv2.resize(out, (MAX_WIDTH, int(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        raise RuntimeError("Не вдалося закодувати зображення")
    return buf.tobytes()


# ---------------------------------------------------------------- промпт
def build_prompt(grid: tuple[int, int] = GRID) -> str:
    cols, rows = grid
    return f"""You are a visual QA assistant for web user interfaces.
You are given two screenshots of the same web page, same browser and window size:
IMAGE 1 = REFERENCE (the correct, expected appearance).
IMAGE 2 = CURRENT (the one being tested).
Both images have the same thin grid drawn on top. Every cell has a label: columns A-{chr(64 + cols)} (left to right) and rows 1-{rows} (top to bottom), for example "B3". The grid is only an overlay for locating things; ignore it when judging the page.

Task: find visual defects in CURRENT compared with REFERENCE, for example: a missing or hidden element, an element that moved or shifted, a changed color, overlapping elements, a changed font size, text overflowing its container.
Ignore tiny rendering differences (anti-aliasing, sub-pixel shifts of about 1 px, imperceptible color differences).
For every defect list the grid cells where it is visible (include the cells where an element used to be if it moved or disappeared).

Answer with JSON only, no extra text, exactly in this form:
{{"defects": [{{"cells": ["B3", "C3"], "type": "missing", "description": "short description"}}]}}
Allowed values for "type": missing, shifted, color, overlap, font_size, text_overflow, other.
If CURRENT has no defects, answer {{"defects": []}}."""


# ---------------------------------------------------------------- виклики моделей
def _call_gemini(png_ref: bytes, png_cur: bytes, prompt: str) -> str:
    from google import genai
    from google.genai import types
    client = genai.Client()          # ключ береться зі змінної GEMINI_API_KEY (або GOOGLE_API_KEY)
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            prompt,
            "IMAGE 1 (REFERENCE):", types.Part.from_bytes(data=png_ref, mime_type="image/png"),
            "IMAGE 2 (CURRENT):", types.Part.from_bytes(data=png_cur, mime_type="image/png"),
        ],
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    return resp.text or ""


def _ollama_chat(png_ref: bytes, png_cur: bytes, prompt: str, use_format: bool, think):
    """Один запит до Ollama. Повертає (текст відповіді, текст роздумів, done_reason)."""
    import base64
    import requests
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt,
                      "images": [base64.b64encode(png_ref).decode(), base64.b64encode(png_cur).decode()]}],
        "stream": False, "keep_alive": "30m",
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024},
    }
    if use_format:
        payload["format"] = "json"
    if think is not None:
        payload["think"] = think                 # вимкнути режим «роздумів» (qwen3-vl)
    url = "http://localhost:11434/api/chat"
    r = requests.post(url, json=payload, timeout=900)
    if r.status_code == 400 and think is not None:   # якщо модель не знає параметра think
        payload.pop("think")
        r = requests.post(url, json=payload, timeout=900)
    r.raise_for_status()
    data = r.json()
    msg = data.get("message") or {}
    if os.environ.get("LLM_DEBUG"):
        short = {k: v for k, v in data.items() if k != "context"}
        print("[OLLAMA]", json.dumps(short, ensure_ascii=False)[:1500])
    return msg.get("content") or "", msg.get("thinking") or "", data.get("done_reason")


def _call_ollama(png_ref: bytes, png_cur: bytes, prompt: str) -> str:
    """Спершу з форматом JSON, при порожній відповіді ще раз без нього."""
    notes = []
    for use_format in (True, False):
        content, thinking, reason = _ollama_chat(png_ref, png_cur, prompt, use_format, False)
        if content.strip():
            return content
        notes.append(f"{'з JSON-форматом' if use_format else 'без формату'}: текст порожній, "
                     f"роздуми={len(thinking)} симв., done_reason={reason}")
    raise RuntimeError("Ollama двічі повернула порожню відповідь (" + "; ".join(notes) + ")")


def _model_name() -> str:
    return GEMINI_MODEL if BACKEND == "gemini" else OLLAMA_MODEL


def _call_backend(png_ref: bytes, png_cur: bytes, prompt: str) -> str:
    """Виклик моделі з паузами між запитами та повторами при перевищенні ліміту (429/503)."""
    global _last_call, LAST_LATENCY
    fn = _call_gemini if BACKEND == "gemini" else _call_ollama
    delay = 10.0
    for attempt in range(6):
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            t_call = time.perf_counter()
            raw = fn(png_ref, png_cur, prompt)
            LAST_LATENCY = time.perf_counter() - t_call
            _last_call = time.time()
            return raw
        except Exception as e:                       # noqa: BLE001
            _last_call = time.time()
            msg = str(e)
            temporary = any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500"))
            quota = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            if not temporary or attempt == 5 or (quota and attempt >= 3):
                raise
            print(f"[LLM] тимчасова помилка, чекаю {delay:.0f} с і повторюю ({attempt + 1}/5)")
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("недосяжний код")


def ask_llm(reference_img: np.ndarray, current_img: np.ndarray, prompt: str | None = None,
            use_cache: bool = True) -> str:
    """Показати моделі еталон і поточний знімок, повернути сирий текст відповіді.

    Відповідь кешується в data/llm_cache/ (ключ = бекенд + модель + промпт + обидва зображення).
    """
    global LAST_LATENCY
    prompt = prompt or build_prompt()
    png_ref, png_cur = prepare_image(reference_img), prepare_image(current_img)
    key = hashlib.sha256(b"|".join([BACKEND.encode(), _model_name().encode(), prompt.encode(),
                                    png_ref, png_cur])).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    if use_cache and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        LAST_LATENCY = data.get("latency_s")
        return data["raw"]
    raw = _call_backend(png_ref, png_cur, prompt)
    if not raw.strip():
        raise RuntimeError("Модель повернула порожню відповідь (у кеш не записано)")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"backend": BACKEND, "model": _model_name(), "latency_s": LAST_LATENCY,
                                "raw": raw}, ensure_ascii=False, indent=1), encoding="utf-8")
    return raw


# ---------------------------------------------------------------- розбір відповіді
def parse_claims(raw: str, grid: tuple[int, int] = GRID) -> list[Claim]:
    """Розібрати JSON-відповідь у список Claim. Сміття та невалідний JSON -> порожній список.

    Підписи комірок переводяться в індекси; некоректні підписи відкидаються. Твердження без жодної
    коректної комірки лишається з cells=[] (місце не вказано, перевірити його неможливо).
    """
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    defects = data.get("defects") if isinstance(data, dict) else None
    if not isinstance(defects, list):
        return []

    claims = []
    for d in defects:
        if not isinstance(d, dict):
            continue
        idx = sorted({i for i in (label_to_index(c, grid) for c in (d.get("cells") or [])) if i is not None})
        dtype = str(d.get("type", "other")).strip().lower()
        claims.append(Claim(element=None, cells=idx,
                            defect_type=dtype if dtype in ALLOWED_TYPES else "other",
                            description=str(d.get("description", "")).strip()))
    return claims


def find_claims(reference_img: np.ndarray, current_img: np.ndarray,
                grid: tuple[int, int] = GRID) -> tuple[list[Claim], str]:
    """Зручна обгортка: запит до LLM + розбір. Повертає (твердження, сирий текст)."""
    raw = ask_llm(reference_img, current_img, build_prompt(grid))
    return parse_claims(raw, grid), raw
