"""Playwright: відкрити сторінку, зробити скриншот, зібрати елементи."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from .config import RunConfig

NO_ANIM_CSS = "*, *::before, *::after { animation: none !important; transition: none !important; caret-color: transparent !important; }"


def capture(cfg: RunConfig, out_path: Path, extra_css: str | None = None,
            track_selector: str | None = None) -> dict:
    """Зробити скриншот у заданій конфігурації.

    extra_css       - CSS, що вноситься ПІСЛЯ завантаження (так ми імітуємо дефект/зміну)
    track_selector  - елемент, чий bbox потрібно виміряти до і після зміни
    Повертає {"before": bbox|None, "after": bbox|None}, bbox = {x, y, width, height}.

    TODO (для вас): додати маскування динамічних зон; перевірити відтворюваність.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = cfg.viewport
    info = {"before": None, "after": None}

    def box(page):
        if not track_selector:
            return None
        return page.locator(track_selector).bounding_box(timeout=2000)

    with sync_playwright() as p:
        browser = getattr(p, cfg.browser).launch()
        ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1)
        page = ctx.new_page()
        page.goto(cfg.url, wait_until="networkidle")
        page.add_style_tag(content=NO_ANIM_CSS)
        page.evaluate("document.fonts.ready.then(() => true)")
        info["before"] = box(page)
        if extra_css:
            page.add_style_tag(content=extra_css)
            page.wait_for_timeout(50)
        info["after"] = box(page)
        page.screenshot(path=str(out_path))
        browser.close()
    return info


def list_elements(cfg: RunConfig) -> list[dict]:
    """Видимі елементи сторінки: [{"selector": ..., "bbox": (x, y, w, h)}].

    TODO: обрати, які саме елементи віддавати LLM (button, input, h1, img, a...).
    """
    raise NotImplementedError
