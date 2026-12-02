"""Параметри системи в одному місці."""
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__import__("os").environ.get("VT_DATA", "data"))
BASELINES_DIR = DATA_DIR / "baselines"
REPORTS_DIR = DATA_DIR / "reports"


@dataclass(frozen=True)
class RunConfig:
    """Одна конфігурація середовища = один набір еталонів."""
    page: str               # назва сторінки, напр. "form"
    url: str
    browser: str = "chromium"           # chromium | firefox | webkit
    viewport: tuple[int, int] = (1366, 768)

    @property
    def key(self) -> str:
        w, h = self.viewport
        return f"{self.page}/{self.browser}_{w}x{h}"


GRID = (8, 6)        # колонки x рядки

# --- параметри k-NN (основні значення; в експерименті також проганяється сітка значень) ---
K = 3                # кількість сусідів
FLOOR_REL = 0.01     # нижня межа σ = FLOOR_REL * (|середнє| + 1)
MARGIN = 1.2         # запас до калібрувального максимуму (такий самий, як у піксельної лінії)
TAU_MIN = 0.1        # технічна нижня межа порогу (щоб поріг не дорівнював нулю)