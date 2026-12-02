"""k-NN як виявлення аномалій по комірках сітки.

Оцінка комірки = відстань (евклідова, у стандартизованому просторі) до k-го найближчого
еталонного вектора ТІЄЇ САМОЇ комірки.
Поріг tau кожної комірки = MARGIN x максимальна оцінка цієї комірки на КАЛІБРУВАЛЬНИХ допустимих
змінах (тест не використовується). Знімок вважається дефектним, якщо оцінка хоча б однієї комірки
перевищує її поріг.
Відстані рахуються напряму через numpy: еталонів лише десятки, це еквівалентно NearestNeighbors.
"""
import numpy as np
from .config import K, FLOOR_REL, MARGIN, TAU_MIN


class ReferenceModel:
    """Модель «норми», побудована з еталонів однієї конфігурації."""

    def __init__(self, k: int = K, floor_rel: float = FLOOR_REL):
        self.k = k
        self.floor_rel = floor_rel
        self.mean = None      # (n_cells, n_features)
        self.scale = None     # (n_cells, n_features): σ з нижньою межею
        self.refs = None      # (n_refs, n_cells, n_features), стандартизовані еталони
        self.tau = None       # (n_cells,)

    def fit(self, ref_features: list[np.ndarray]) -> "ReferenceModel":
        """Запам'ятати еталони, порахувати середнє та σ по кожній комірці й ознаці."""
        refs = np.stack(ref_features)
        self.mean = refs.mean(axis=0)
        std = refs.std(axis=0)
        # без нижньої межі ділення на σ≈0 дало б величезні числа
        self.scale = np.maximum(std, self.floor_rel * (np.abs(self.mean) + 1.0))
        self.refs = (refs - self.mean) / self.scale
        return self

    def score_cells(self, features: np.ndarray) -> np.ndarray:
        """Оцінка аномальності кожної комірки: форма (n_cells,)."""
        z = (features - self.mean) / self.scale                        # (C, F)
        dist = np.linalg.norm(self.refs - z[None, :, :], axis=2)       # (R, C)
        k = min(self.k, dist.shape[0])
        return np.sort(dist, axis=0)[k - 1]                            # k-та найменша відстань

    def calibrate_tau(self, cal_features: list[np.ndarray], margin: float = MARGIN,
                      tau_min: float = TAU_MIN) -> np.ndarray:
        """Поріг кожної комірки за калібрувальними ДОПУСТИМИМИ змінами."""
        scores = np.stack([self.score_cells(f) for f in cal_features])  # (N, C)
        self.tau = np.maximum(scores.max(axis=0) * margin, tau_min)
        return self.tau

    def predict(self, features: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray]:
        """Повернути (є_дефект, оцінки комірок, відношення оцінка/поріг по комірках)."""
        scores = self.score_cells(features)
        ratio = scores / self.tau
        return bool((ratio > 1.0).any()), scores, ratio