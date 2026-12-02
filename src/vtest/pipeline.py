"""Повний конвеєр: скриншот -> ознаки -> LLM -> k-NN верифікація -> звіт."""
from pathlib import Path
from .config import RunConfig
from . import browser, baseline, preprocess, features, llm_client, verify, report
from .knn import ReferenceModel


def build_model(cfg: RunConfig) -> ReferenceModel:
    """Побудувати та відкалібрувати модель норми з еталонів (робиться один раз)."""
    refs = [preprocess.normalize(i) for i in baseline.load_baselines(cfg)]
    ref_feats = [features.image_features(i) for i in refs]
    return ReferenceModel().fit(ref_feats)


def run_check(cfg: RunConfig, model: ReferenceModel) -> dict:
    """Перевірити поточний стан сторінки.

    Кроки (кожен реалізується й тестується окремо):
      1. browser.capture + browser.list_elements
      2. preprocess + features.image_features
      3. model.score_cells -> оцінки комірок
      4. llm_client: prompt -> ask_llm -> parse_claims
      5. verify.verify_claims -> final_verdict
      6. report.build_report
    ВАЖЛИВО: не реалізовувати кроки 4-5, доки не працюють 1-3 та піксельна базова лінія.
    """
    raise NotImplementedError
