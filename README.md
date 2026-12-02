# Visual testing: Playwright + LLM + k-NN

Запуск тестів: `pip install -r requirements.txt && playwright install && PYTHONPATH=src pytest`

Порядок реалізації: browser -> baseline -> preprocess -> features -> pixel_diff
-> knn -> (лише потім) llm_client -> verify -> report -> pipeline.
