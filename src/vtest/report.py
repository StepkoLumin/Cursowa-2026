"""Звіт: еталон, поточний знімок, підтверджені та відхилені твердження."""
from pathlib import Path
from .verify import Verdict


def build_report(cfg_key: str, verdicts: list[Verdict], current_png: Path,
                 reference_png: Path, out_dir: Path) -> Path:
    """Згенерувати HTML (Jinja2) + JSON з результатами.

    TODO: намалювати рамки підтверджених областей на знімку (cv2.rectangle),
          окремо показати відхилені твердження (потенційні галюцинації).
    """
    raise NotImplementedError
