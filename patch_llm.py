import re
from pathlib import Path

p = Path("src/vtest/llm_client.py")
s = p.read_text(encoding="utf-8")
if "_ollama_chat" in s:
    print("Файл уже оновлено, нічого робити не треба.")
    raise SystemExit

NEW_FN = '''def _ollama_chat(png_ref: bytes, png_cur: bytes, prompt: str, use_format: bool, think):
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
'''

pattern = re.compile(r"def _call_ollama\(.*?return r\.json\(\)\[\"message\"\]\[\"content\"\]\n", re.DOTALL)
if not pattern.search(s):
    print("УВАГА: стару функцію _call_ollama не знайдено, файл відрізняється від очікуваного.")
    raise SystemExit(1)
s = pattern.sub(lambda m: NEW_FN, s, count=1)

old = "    raw = _call_backend(png_ref, png_cur, prompt)\n    CACHE_DIR.mkdir(parents=True, exist_ok=True)"
new = ("    raw = _call_backend(png_ref, png_cur, prompt)\n"
       "    if not raw.strip():\n"
       "        raise RuntimeError(\"Модель повернула порожню відповідь (у кеш не записано)\")\n"
       "    CACHE_DIR.mkdir(parents=True, exist_ok=True)")
if old in s:
    s = s.replace(old, new)
else:
    print("Попередження: місце для перевірки порожніх відповідей не знайдено (не критично).")

p.write_text(s, encoding="utf-8")
print("Готово: файл оновлено. Рядків:", len(s.splitlines()))
