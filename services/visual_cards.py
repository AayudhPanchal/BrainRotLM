"""
On-screen visual cards for reels.

- render_code_card: syntax-highlighted code in an editor-style window.
- contain_card:     fit a fetched image *inside* a white rounded card
                    (no cropping, so diagrams keep their labels).
"""

import hashlib
import io
import os
from typing import Optional

from PIL import Image, ImageDraw, ImageFilter, ImageFont

CARD_MAX_W = 940
CARD_MAX_H = 720


def _rounded_mask(size, radius):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], radius=radius, fill=255)
    return mask


def _with_shadow(card: Image.Image, radius: int, blur: int = 14, offset: int = 8) -> Image.Image:
    """Return card on a transparent canvas with a soft drop shadow."""
    pad = blur * 2
    w, h = card.size
    canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [pad, pad + offset, pad + w, pad + h + offset], radius=radius, fill=(0, 0, 0, 150)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
    canvas.alpha_composite(shadow)
    canvas.alpha_composite(card, (pad, pad))
    return canvas


def _fit(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    scale = min(max_w / img.width, max_h / img.height)
    if abs(scale - 1) < 1e-3:
        return img
    return img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)


def render_code_card(code: str, lang: str, out_dir: str,
                     max_w: int = CARD_MAX_W, max_h: int = CARD_MAX_H) -> Optional[str]:
    """Render code to an editor-window PNG. Returns path, or None on failure."""
    from pygments import highlight
    from pygments.formatters import ImageFormatter
    from pygments.lexers import TextLexer, get_lexer_by_name

    os.makedirs(out_dir, exist_ok=True)
    key = hashlib.md5(f"{lang}\n{code}".encode()).hexdigest()[:12]
    out_path = os.path.join(out_dir, f"code_{key}.png")
    if os.path.isfile(out_path):
        return out_path

    try:
        lexer = get_lexer_by_name(lang)
    except Exception:
        lexer = TextLexer()

    png = None
    for font in ("Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Courier New"):
        try:
            png = highlight(code, lexer, ImageFormatter(
                style="monokai", font_name=font, font_size=34, line_numbers=False,
                line_pad=10, image_pad=34,
            ))
            break
        except Exception:
            continue
    if png is None:
        print("  [Code card] Pygments could not find a monospace font.")
        return None

    body = Image.open(io.BytesIO(png)).convert("RGBA")
    bg = body.getpixel((2, 2))

    # Editor chrome: title bar with traffic-light dots.
    bar_h = 54
    win = Image.new("RGBA", (max(body.width, 520), body.height + bar_h), bg)
    d = ImageDraw.Draw(win)
    d.rectangle([0, 0, win.width, bar_h], fill=(30, 31, 26, 255))
    for i, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 30 + i * 32
        d.ellipse([cx - 9, bar_h // 2 - 9, cx + 9, bar_h // 2 + 9], fill=col)
    try:
        label_font = ImageFont.truetype("consola.ttf", 24)
    except Exception:
        label_font = ImageFont.load_default()
    ext = {"python": "py", "javascript": "js", "java": "java", "cpp": "cpp", "c++": "cpp", "go": "go"}.get(lang, lang)
    d.text((win.width // 2, bar_h // 2), f"solution.{ext}", fill=(200, 200, 190), font=label_font, anchor="mm")
    win.alpha_composite(body, (0, bar_h))

    radius = 22
    win = _fit(win, max_w - 60, max_h - 60)
    win.putalpha(_rounded_mask(win.size, radius))
    _with_shadow(win, radius).save(out_path)
    return out_path


def contain_card(image_path: str, out_dir: str,
                 max_w: int = CARD_MAX_W, max_h: int = CARD_MAX_H) -> Optional[str]:
    """Fit an image inside a white rounded card without cropping."""
    try:
        img = Image.open(image_path).convert("RGBA")
    except Exception as e:
        print(f"  [Image card] Could not open {image_path}: {e}")
        return None
    pad, radius = 22, 26
    # _fit scales up as well as down, so small images stay readable on a phone.
    inner = _fit(img, max_w - 60 - pad * 2, max_h - 60 - pad * 2)
    card = Image.new("RGBA", (inner.width + pad * 2, inner.height + pad * 2), (255, 255, 255, 255))
    card.alpha_composite(inner, (pad, pad))
    card.putalpha(_rounded_mask(card.size, radius))
    base = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(out_dir, f"{base}_card.png")
    _with_shadow(card, radius).save(out_path)
    return out_path
