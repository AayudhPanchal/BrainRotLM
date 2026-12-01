"""
On-screen graphics for dialogue reels, rendered as transparent PNGs.

Every card shares the same width, corner radius and drop shadow so the reel
looks like one consistent design system:

    image_card     web image fitted (never cropped) into a white card + caption bar
    code_card      editor-style window, optional highlighted lines
    keypoint_card  big takeaway headline with optional bullet lines
    flow_card      process diagram drawn from its steps (correct by construction)
    layers_card    hierarchy / stack drawn from its levels (correct by construction)
    title_pill     persistent header with the reel title
    speaker_sprite character avatar (mirrored on the right side)

Results are cached by content hash, so re-rendering a script is cheap.
"""

import logging
import hashlib
import io
import os
from typing import List, Optional, Sequence

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import reel_style as style
from core.script_model import MAX_DIAGRAM_STEPS

log = logging.getLogger(__name__)

SHADOW_BLUR = 14
SHADOW_PAD = SHADOW_BLUR * 2
INNER_W = style.CARD_W - SHADOW_PAD * 2       # card width without its shadow
INNER_MAX_H = style.CARD_MAX_H - SHADOW_PAD * 2
RADIUS = 26

_BOLD_FONTS = ["ariblk.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
_TEXT_FONTS = ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]
_MONO_FONTS = ["consola.ttf", "CascadiaMono.ttf", "DejaVuSansMono.ttf", "cour.ttf"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_font(size: int, kind: str = "text") -> ImageFont.FreeTypeFont:
    """kind: 'heavy' (headlines), 'text' (bold body) or 'mono' (code labels)."""
    names = {"heavy": _BOLD_FONTS, "text": _TEXT_FONTS, "mono": _MONO_FONTS}[kind]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _cache_path(out_dir: str, prefix: str, *parts) -> str:
    os.makedirs(out_dir, exist_ok=True)
    key = hashlib.md5(repr(parts).encode("utf-8")).hexdigest()[:12]
    return os.path.join(out_dir, f"{prefix}_{key}.png")


def _rounded_mask(size, radius: int) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], radius=radius, fill=255)
    return mask


def _fit(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    """Scale (up or down) to fit inside max_w x max_h, keeping aspect ratio."""
    scale = min(max_w / img.width, max_h / img.height)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img if size == img.size else img.resize(size, Image.LANCZOS)


def _wrap(text: str, font, max_w: int) -> List[str]:
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if measure.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _save_card(card: Image.Image, path: str) -> str:
    """Round the corners, add a soft drop shadow and save."""
    card = card.convert("RGBA")
    card.putalpha(_rounded_mask(card.size, RADIUS))
    w, h = card.size
    canvas = Image.new("RGBA", (w + SHADOW_PAD * 2, h + SHADOW_PAD * 2), (0, 0, 0, 0))
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [SHADOW_PAD, SHADOW_PAD + 8, SHADOW_PAD + w, SHADOW_PAD + h + 8], radius=RADIUS, fill=(0, 0, 0, 150)
    )
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(SHADOW_BLUR)))
    canvas.alpha_composite(card, (SHADOW_PAD, SHADOW_PAD))
    canvas.save(path)
    return path


def _hex(rgb_hex: str):
    return tuple(int(rgb_hex[i:i + 2], 16) for i in (0, 2, 4))


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------

def image_card(image_path: str, caption: str, out_dir: str) -> Optional[str]:
    """Web image fitted inside a white card, with an optional caption bar."""
    path = _cache_path(out_dir, "img", os.path.abspath(image_path), caption)
    if os.path.isfile(path):
        return path
    try:
        img = Image.open(image_path).convert("RGBA")
    except Exception as e:
        log.warning(f"[Card] Could not open {image_path}: {e}")
        return None

    pad = 22
    font = load_font(46, "heavy")
    caption_lines = _wrap(caption.upper(), font, INNER_W - pad * 2)[:2] if caption else []
    caption_h = (len(caption_lines) * 58 + 34) if caption_lines else 0

    pic = _fit(img, INNER_W - pad * 2, INNER_MAX_H - pad * 2 - caption_h)
    card = Image.new("RGBA", (INNER_W, pic.height + pad * 2 + caption_h), style.CARD_LIGHT + (255,))
    card.alpha_composite(pic, ((INNER_W - pic.width) // 2, pad))

    if caption_lines:
        d = ImageDraw.Draw(card)
        top = pic.height + pad * 2
        d.rectangle([0, top, INNER_W, card.height], fill=style.CARD_DARK)
        for i, line in enumerate(caption_lines):
            d.text((INNER_W // 2, top + 17 + 29 + i * 58), line, font=font, fill=_hex(style.ACCENT), anchor="mm")
    return _save_card(card, path)


def code_card(code: str, lang: str, out_dir: str, highlight: Sequence[int] = ()) -> Optional[str]:
    """Syntax-highlighted code in an editor window; `highlight` = 1-based line numbers."""
    from pygments import highlight as pyg_highlight
    from pygments.formatters import ImageFormatter
    from pygments.lexers import TextLexer, get_lexer_by_name

    highlight = sorted(set(highlight))
    path = _cache_path(out_dir, "code", code, lang, tuple(highlight))
    if os.path.isfile(path):
        return path

    try:
        lexer = get_lexer_by_name(lang)
    except Exception:
        lexer = TextLexer()

    def render(source: str) -> Optional[Image.Image]:
        for font_name in ("Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Courier New"):
            try:
                png = pyg_highlight(source, lexer, ImageFormatter(
                    style=style.CODE_STYLE, font_name=font_name, font_size=34, line_pad=12,
                    image_pad=34, line_numbers=False, hl_lines=highlight, hl_color=style.CODE_HIGHLIGHT,
                ))
                return Image.open(io.BytesIO(png)).convert("RGBA")
            except Exception:
                continue
        return None

    body = render(code)
    if body is None:
        log.warning("[Card] Pygments could not find a monospace font.")
        return None
    # Pygments sizes the image to the longest line; pad it to the full card width
    # so highlighted-line bars span the whole window.
    longest = max((len(l) for l in code.splitlines()), default=1)
    char_w = (body.width - 68) / max(1, longest)
    missing = int((INNER_W - body.width) // char_w) if char_w else 0
    if missing > 0:
        lines = code.splitlines() or [""]
        lines[0] = lines[0] + " " * (longest - len(lines[0]) + missing)
        body = render("\n".join(lines)) or body
    bg = body.getpixel((2, 2))
    bar_h = 56
    body = _fit(body, INNER_W, INNER_MAX_H - bar_h) if body.width > INNER_W else body

    window = Image.new("RGBA", (INNER_W, body.height + bar_h), bg)
    d = ImageDraw.Draw(window)
    d.rectangle([0, 0, INNER_W, bar_h], fill=(30, 31, 26, 255))
    for i, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 32 + i * 32
        d.ellipse([cx - 9, bar_h // 2 - 9, cx + 9, bar_h // 2 + 9], fill=col)
    ext = {"python": "py", "javascript": "js", "typescript": "ts", "cpp": "cpp", "c++": "cpp"}.get(lang, lang)
    d.text((INNER_W // 2, bar_h // 2), f"solution.{ext}", fill=(200, 200, 190), font=load_font(26, "mono"), anchor="mm")
    window.alpha_composite(body, (0, bar_h))
    return _save_card(window, path)


def keypoint_card(text: str, out_dir: str) -> str:
    """First line = big accent headline; following lines = bullet points."""
    path = _cache_path(out_dir, "key", text)
    if os.path.isfile(path):
        return path

    bullet_chars = " -•*·–>"
    rows = [r.strip(bullet_chars) for r in text.strip().splitlines() if r.strip(bullet_chars)]
    headline, bullets = (rows[0] if rows else text), rows[1:4]
    pad = 56
    head_font, bullet_font = load_font(74, "heavy"), load_font(46, "text")
    head_lines = _wrap(headline, head_font, INNER_W - pad * 2)[:3]
    bullet_lines = [_wrap(b, bullet_font, INNER_W - pad * 2 - 50) for b in bullets]

    height = pad * 2 + len(head_lines) * 88 + (30 if bullets else 0) + sum(len(b) * 60 + 14 for b in bullet_lines)
    card = Image.new("RGBA", (INNER_W, height), style.CARD_DARK + (255,))
    d = ImageDraw.Draw(card)
    d.rectangle([0, 0, 12, height], fill=_hex(style.ACCENT))  # accent stripe

    y = pad
    for line in head_lines:
        d.text((INNER_W // 2, y + 44), line, font=head_font, fill=_hex(style.ACCENT), anchor="mm")
        y += 88
    y += 30 if bullets else 0
    for wrapped in bullet_lines:
        d.ellipse([pad + 4, y + 20, pad + 22, y + 38], fill=(255, 255, 255))
        for line in wrapped:
            d.text((pad + 50, y + 30), line, font=bullet_font, fill=(240, 240, 240), anchor="lm")
            y += 60
        y += 14
    return _save_card(card, path)


def flow_card(steps: List[str], caption: str, out_dir: str) -> str:
    """A process diagram drawn from its steps: numbered boxes joined by arrows, top to bottom."""
    path = _cache_path(out_dir, "flow", tuple(steps), caption)
    if os.path.isfile(path):
        return path
    steps = steps[:MAX_DIAGRAM_STEPS]   # review rejects longer; never reached in practice
    pad, gap, header = 40, 34, (92 if caption else 0)
    avail = INNER_MAX_H - pad * 2 - header
    box_h = int(min(96, (avail - gap * (len(steps) - 1)) / len(steps)))
    font = load_font(max(30, min(44, box_h // 2)), "text")
    num_font = load_font(max(26, min(38, box_h // 2)), "heavy")
    height = pad * 2 + header + len(steps) * box_h + (len(steps) - 1) * gap

    card = Image.new("RGBA", (INNER_W, height), style.CARD_DARK + (255,))
    d = ImageDraw.Draw(card)
    accent = _hex(style.ACCENT)
    if caption:
        d.text((INNER_W // 2, pad + 30), caption.upper(), font=load_font(46, "heavy"), fill=accent, anchor="mm")

    left, right = pad + 10, INNER_W - pad - 10
    y = pad + header
    for i, step in enumerate(steps):
        d.rounded_rectangle([left, y, right, y + box_h], radius=18, fill=(40, 42, 54), outline=accent, width=3)
        cx = left + box_h // 2 + 6
        d.ellipse([cx - box_h * 0.3, y + box_h * 0.2, cx + box_h * 0.3, y + box_h * 0.8], fill=accent)
        d.text((cx, y + box_h // 2), str(i + 1), font=num_font, fill=style.CARD_DARK, anchor="mm")
        text = _wrap(step, font, right - (cx + box_h // 2) - 24)[0]
        d.text((cx + box_h // 2 + 10, y + box_h // 2), text, font=font, fill=(240, 240, 240), anchor="lm")
        if i < len(steps) - 1:   # arrow to the next step
            ax, top, bottom = INNER_W // 2, y + box_h + 4, y + box_h + gap - 4
            d.line([ax, top, ax, bottom - 10], fill=accent, width=5)
            d.polygon([(ax - 12, bottom - 12), (ax + 12, bottom - 12), (ax, bottom)], fill=accent)
        y += box_h + gap
    return _save_card(card, path)


def layers_card(levels: List[str], caption: str, out_dir: str) -> str:
    """A hierarchy / stack drawn from its levels, top to bottom; 'Name: detail' splits into two columns.

    Levels get progressively wider (a pyramid), the common way hierarchies are taught.
    """
    path = _cache_path(out_dir, "layers", tuple(levels), caption)
    if os.path.isfile(path):
        return path
    levels = levels[:MAX_DIAGRAM_STEPS]
    pad, gap, header = 40, 14, (92 if caption else 0)
    avail = INNER_MAX_H - pad * 2 - header
    row_h = int(min(100, (avail - gap * (len(levels) - 1)) / len(levels)))
    name_font = load_font(max(30, min(42, row_h // 2)), "heavy")
    detail_font = load_font(max(26, min(34, row_h // 2 - 6)), "text")
    height = pad * 2 + header + len(levels) * row_h + (len(levels) - 1) * gap

    card = Image.new("RGBA", (INNER_W, height), style.CARD_DARK + (255,))
    d = ImageDraw.Draw(card)
    accent = _hex(style.ACCENT)
    if caption:
        d.text((INNER_W // 2, pad + 30), caption.upper(), font=load_font(46, "heavy"), fill=accent, anchor="mm")

    full_w = INNER_W - pad * 2
    y = pad + header
    for i, level in enumerate(levels):
        name, _, detail = level.partition(":")
        width = int(full_w * (0.55 + 0.45 * i / max(1, len(levels) - 1))) if len(levels) > 1 else full_w
        left = (INNER_W - width) // 2
        shade = 46 + i * 8
        d.rounded_rectangle([left, y, left + width, y + row_h], radius=16,
                            fill=(shade, shade + 2, shade + 12), outline=accent, width=3)
        text_w = width - 40
        if detail.strip():
            d.text((left + 20, y + row_h // 2), _wrap(name.strip(), name_font, text_w // 2)[0],
                   font=name_font, fill=accent, anchor="lm")
            d.text((left + width - 20, y + row_h // 2), _wrap(detail.strip(), detail_font, text_w // 2)[0],
                   font=detail_font, fill=(235, 235, 235), anchor="rm")
        else:
            d.text((INNER_W // 2, y + row_h // 2), _wrap(name.strip(), name_font, text_w)[0],
                   font=name_font, fill=accent, anchor="mm")
        y += row_h + gap
    return _save_card(card, path)


def title_pill(title: str, out_dir: str) -> str:
    """Rounded header pill with the reel title."""
    path = _cache_path(out_dir, "title", title)
    if os.path.isfile(path):
        return path
    font = load_font(48, "heavy")
    text = _wrap(title.upper(), font, style.FRAME_W - 260)[0]
    width = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(text, font=font)) + 90
    pill = Image.new("RGBA", (width, 92), (0, 0, 0, 0))
    d = ImageDraw.Draw(pill)
    d.rounded_rectangle([0, 0, width - 1, 91], radius=46, fill=(12, 12, 16, 215), outline=_hex(style.ACCENT), width=4)
    d.text((width // 2, 46), text, font=font, fill=(255, 255, 255), anchor="mm")
    pill.save(path)
    return path


# Mouth shape -> (width factor, height factor) relative to the mouth width.
MOUTH_SHAPES = {"small": (0.80, 0.28), "wide": (1.00, 0.55), "round": (0.60, 0.55)}


def _draw_open_mouth(avatar: Image.Image, x: float, y: float, w: float, shape: str = "wide") -> Image.Image:
    """Paint over the drawn closed mouth with skin colour, then draw an open one of `shape`."""
    out = avatar.copy()
    d = ImageDraw.Draw(out)
    skin = avatar.getpixel((int(x + w * 0.75), int(y - w * 0.25)))   # cheek, beside the mouth
    d.ellipse([x - w * 0.78, y - w * 0.26, x + w * 0.78, y + w * 0.26], fill=skin)
    fw, fh = MOUTH_SHAPES[shape]
    mw, h = w * fw, w * fh
    d.ellipse([x - mw / 2, y - h * 0.30, x + mw / 2, y + h * 0.70], fill=(70, 22, 26, 255),
              outline=(40, 12, 14, 255), width=2)
    if fh >= 0.4:   # tongue only shows when the mouth is properly open
        d.ellipse([x - mw * 0.28, y + h * 0.28, x + mw * 0.28, y + h * 0.62], fill=(190, 80, 85, 255))
    return out


def speaker_sprite(avatar_path: str, flip: bool, out_dir: str, mouth=None, shape: str = "wide") -> Optional[str]:
    """Character avatar trimmed to its visible pixels, mirrored when on the right side.

    mouth=(x, y, width) in the avatar's own pixels draws a mouth frame of `shape`
    for lip-sync; all frames share the same crop, so they overlay exactly.
    """
    path = _cache_path(out_dir, "sprite", os.path.abspath(avatar_path), flip, style.SPRITE_AVATAR_SIZE,
                       mouth, shape if mouth else None)
    if os.path.isfile(path):
        return path
    try:
        avatar = Image.open(avatar_path).convert("RGBA")
    except Exception as e:
        log.warning(f"[Sprite] Could not open {avatar_path}: {e}")
        return None
    bbox = avatar.getbbox() or (0, 0, *avatar.size)
    if mouth:
        avatar = _draw_open_mouth(avatar, *mouth, shape=shape)
    avatar = avatar.crop(bbox)
    avatar = _fit(avatar, style.SPRITE_AVATAR_SIZE, style.SPRITE_AVATAR_SIZE)
    if flip:
        avatar = avatar.transpose(Image.FLIP_LEFT_RIGHT)
    avatar.save(path)
    return path
