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

Results are cached by content hash, so re-rendering a script is cheap.
"""

import logging
import hashlib
import io
import os
from typing import List, NamedTuple, Optional, Sequence

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import reel_style as style
from config.icons import icon_file
from core.script_model import MAX_DIAGRAM_STEPS

log = logging.getLogger(__name__)

SHADOW_BLUR = 14
SHADOW_PAD = SHADOW_BLUR * 2
INNER_W = style.CARD_W - SHADOW_PAD * 2       # card width without its shadow
INNER_MAX_H = style.CARD_MAX_H - SHADOW_PAD * 2
RADIUS = 26
TITLE_FONT = 46
EXPLAINED_BRIGHTNESS, UPCOMING_BRIGHTNESS = 0.7, 0.3
CARD_VERSION = 2               # bump when the drawing changes, so cached cards are redrawn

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
    key = hashlib.md5(repr((CARD_VERSION, *parts)).encode("utf-8")).hexdigest()[:12]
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


CODE_FONTS = ("Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Courier New")
EDITOR_BAR_H = 56
EDITOR_BUTTONS = [(255, 95, 86), (255, 189, 46), (39, 201, 63)]
FILE_EXTENSIONS = {"python": "py", "javascript": "js", "typescript": "ts", "cpp": "cpp", "c++": "cpp"}


def code_card(code: str, lang: str, out_dir: str, highlight: Sequence[int] = ()) -> Optional[str]:
    """Syntax-highlighted code in an editor window; `highlight` = 1-based line numbers."""
    highlight = sorted(set(highlight))
    path = _cache_path(out_dir, "code", code, lang, tuple(highlight))
    if os.path.isfile(path):
        return path
    body = _render_code(code, lang, highlight)
    if body is None:
        log.warning("[Card] Pygments could not find a monospace font.")
        return None
    if body.width > INNER_W:
        body = _fit(body, INNER_W, INNER_MAX_H - EDITOR_BAR_H)
    return _save_card(_editor_window(body, lang), path)


def _render_code(code: str, lang: str, highlight: List[int]) -> Optional[Image.Image]:
    """The code as an image exactly INNER_W wide, so highlight bars span the whole window.

    Pygments sizes the image to the longest line, so the first line is padded with
    spaces and the code rendered again.
    """
    body = _pygments_image(code, lang, highlight)
    if body is None:
        return None
    longest = max((len(line) for line in code.splitlines()), default=1)
    char_w = (body.width - 68) / max(1, longest)
    missing = int((INNER_W - body.width) // char_w) if char_w else 0
    if missing <= 0:
        return body
    lines = code.splitlines() or [""]
    lines[0] += " " * (longest - len(lines[0]) + missing)
    return _pygments_image("\n".join(lines), lang, highlight) or body


def _pygments_image(code: str, lang: str, highlight: List[int]) -> Optional[Image.Image]:
    from pygments import highlight as render
    from pygments.formatters import ImageFormatter
    from pygments.lexers import TextLexer, get_lexer_by_name

    try:
        lexer = get_lexer_by_name(lang)
    except Exception:
        lexer = TextLexer()
    for font_name in CODE_FONTS:
        try:
            png = render(code, lexer, ImageFormatter(
                style=style.CODE_STYLE, font_name=font_name, font_size=34, line_pad=12,
                image_pad=34, line_numbers=False, hl_lines=highlight, hl_color=style.CODE_HIGHLIGHT,
            ))
            return Image.open(io.BytesIO(png)).convert("RGBA")
        except Exception:
            continue
    return None


def _editor_window(body: Image.Image, lang: str) -> Image.Image:
    """`body` under an editor title bar: three window buttons and a file name."""
    window = Image.new("RGBA", (INNER_W, body.height + EDITOR_BAR_H), body.getpixel((2, 2)))
    draw = ImageDraw.Draw(window)
    draw.rectangle([0, 0, INNER_W, EDITOR_BAR_H], fill=(30, 31, 26, 255))
    middle = EDITOR_BAR_H // 2
    for i, color in enumerate(EDITOR_BUTTONS):
        cx = 32 + i * 32
        draw.ellipse([cx - 9, middle - 9, cx + 9, middle + 9], fill=color)
    file_name = f"solution.{FILE_EXTENSIONS.get(lang, lang)}"
    draw.text((INNER_W // 2, middle), file_name, fill=(200, 200, 190), font=load_font(26, "mono"), anchor="mm")
    window.alpha_composite(body, (0, EDITOR_BAR_H))
    return window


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


def flow_card(steps: List[str], caption: str, out_dir: str, active: Optional[int] = None) -> str:
    """A process diagram drawn from its steps: numbered boxes joined by arrows, top to bottom.
    `active`: the step lit up while it is being explained; None shows them all alike."""
    path = _cache_path(out_dir, "flow", tuple(steps), caption, active)
    if os.path.isfile(path):
        return path
    steps = steps[:MAX_DIAGRAM_STEPS]   # review rejects longer; never reached in practice
    pad, gap, header = 40, 34, (92 if caption else 0)
    avail = INNER_MAX_H - pad * 2 - header
    box_h = int(min(96, (avail - gap * (len(steps) - 1)) / len(steps)))
    step_font_size = max(26, min(44, box_h // 2))
    num_font = load_font(max(26, min(38, box_h // 2)), "heavy")
    height = pad * 2 + header + len(steps) * box_h + (len(steps) - 1) * gap

    card = Image.new("RGBA", (INNER_W, height), style.CARD_DARK + (255,))
    d = ImageDraw.Draw(card)
    accent = _hex(style.ACCENT)
    if caption:
        _draw_card_title(d, caption, pad)

    left, right = pad + 10, INNER_W - pad - 10
    y = pad + header
    boxes = [(left, y + i * (box_h + gap), right, y + i * (box_h + gap) + box_h) for i in range(len(steps))]
    for i, step in enumerate(steps):
        d.rounded_rectangle([left, y, right, y + box_h], radius=18, fill=(40, 42, 54), outline=accent, width=3)
        cx = left + box_h // 2 + 6
        d.ellipse([cx - box_h * 0.3, y + box_h * 0.2, cx + box_h * 0.3, y + box_h * 0.8], fill=accent)
        d.text((cx, y + box_h // 2), str(i + 1), font=num_font, fill=style.CARD_DARK, anchor="mm")
        text_x = cx + box_h // 2 + 10
        _draw_step_text(d, step, step_font_size, text_x, y, right - 20 - text_x, box_h)
        if i < len(steps) - 1:   # arrow to the next step
            ax, top, bottom = INNER_W // 2, y + box_h + 4, y + box_h + gap - 4
            d.line([ax, top, ax, bottom - 10], fill=accent, width=5)
            d.polygon([(ax - 12, bottom - 12), (ax + 12, bottom - 12), (ax, bottom)], fill=accent)
        y += box_h + gap
    _light_up(card, boxes, active)
    return _save_card(card, path)


def _light_up(card: Image.Image, boxes: Sequence[tuple], active: Optional[int]) -> None:
    """Dim every row but the active one: a little if already explained, more if still to come."""
    if active is None:
        return
    for i, box in enumerate(boxes):
        if i == active:
            continue
        area = tuple(round(edge) for edge in (box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3))
        brightness = EXPLAINED_BRIGHTNESS if i < active else UPCOMING_BRIGHTNESS
        row = card.crop(area)
        shade = Image.new("RGBA", row.size, style.CARD_DARK + (255,))
        card.paste(Image.blend(shade, row, brightness), area[:2])


def _draw_step_text(d: ImageDraw.ImageDraw, step: str, size: int, x: float, box_top: float,
                    max_w: float, box_h: int) -> None:
    """A step's words, centred in its box: on one line if they fit at a readable size, else on two."""
    font = _font_that_fits(step, "text", size, max_w)
    lines = [step]
    if font.size < size * 0.75:
        font, lines = _wrapped_to_fit(step, "text", min(size, int(box_h * 0.36)), max_w, max_lines=2)
    line_h = font.size + 6
    top = box_top + box_h / 2 - line_h * (len(lines) - 1) / 2
    for k, text in enumerate(lines):
        d.text((x, top + k * line_h), text, font=font, fill=(240, 240, 240), anchor="lm")


ICON_SIZE, ICON_LABEL_FONT, ICON_LABEL_LINE = 168, 40, 48


def icons_card(rows: List[str], out_dir: str, shown: Optional[int] = None) -> str:
    """Big icons side by side from "emoji: label" rows. `shown`: only the first few, for a
    one-by-one reveal; the rest keep their place."""
    path = _cache_path(out_dir, "icons", tuple(rows), shown)
    if os.path.isfile(path):
        return path
    pad = 34
    column_w = (INNER_W - pad * 2) // len(rows)
    font = load_font(ICON_LABEL_FONT, "text")
    items = [(emoji.strip(), _wrap(label.strip(), font, column_w - 24)[:2]) for emoji, _, label in (row.partition(":") for row in rows)]
    label_rows = max(len(lines) for _, lines in items)
    card = Image.new("RGBA", (INNER_W, pad * 2 + ICON_SIZE + 16 + label_rows * ICON_LABEL_LINE), style.CARD_DARK + (255,))
    d = ImageDraw.Draw(card)
    for i, (emoji, lines) in enumerate(items[:shown]):
        center = pad + column_w * i + column_w // 2
        icon = emoji_picture(emoji)
        if icon:
            card.alpha_composite(icon.resize((ICON_SIZE, ICON_SIZE), Image.LANCZOS), (center - ICON_SIZE // 2, pad))
        for k, line in enumerate(lines):
            d.text((center, pad + ICON_SIZE + 40 + k * ICON_LABEL_LINE), line, font=font, fill=(255, 255, 255), anchor="mm")
    return _save_card(card, path)


def emoji_picture(emoji: str) -> Optional[Image.Image]:
    path = icon_file(emoji)
    if path is None:
        log.warning(f"No picture for {emoji!r} in assets/emoji")
        return None
    return Image.open(path).convert("RGBA")


CHAT_MINE, CHAT_THEIRS = (46, 125, 246), (58, 60, 70)


def chat_card(messages: List[str], out_dir: str) -> str:
    """A chat screenshot from "Name: message" rows: the first person's bubbles on the right, replies on the left."""
    path = _cache_path(out_dir, "chat", tuple(messages))
    if os.path.isfile(path):
        return path
    rows = [tuple(part.strip() for part in message.split(":", 1)) for message in messages if ":" in message]
    pad, gap, bubble_h = 38, 20, 96
    card = Image.new("RGBA", (INNER_W, pad * 2 + len(rows) * bubble_h + (len(rows) - 1) * gap), style.CARD_DARK + (255,))
    d = ImageDraw.Draw(card)
    for i, (name, text) in enumerate(rows):
        is_mine = name == rows[0][0]
        font = _font_that_fits(text, "text", 50, INNER_W - pad * 2 - 160)
        width = int(d.textlength(text, font=font)) + 76
        left = INNER_W - pad - width if is_mine else pad
        y = pad + i * (bubble_h + gap)
        d.rounded_rectangle([left, y, left + width, y + bubble_h], radius=44, fill=CHAT_MINE if is_mine else CHAT_THEIRS)
        tail_x = left + width - 34 if is_mine else left
        d.rectangle([tail_x, y + bubble_h - 34, tail_x + 34, y + bubble_h], fill=CHAT_MINE if is_mine else CHAT_THEIRS)
        d.text((left + width // 2, y + bubble_h // 2), text, font=font, fill=(255, 255, 255), anchor="mm")
    return _save_card(card, path)


def _draw_card_title(d: ImageDraw.ImageDraw, title: str, pad: int) -> None:
    """The headline of a drawn card, shrunk until it fits between the card's edges."""
    text = title.upper()
    font = _font_that_fits(text, "heavy", TITLE_FONT, INNER_W - pad * 2)
    d.text((INNER_W // 2, pad + 30), text, font=font, fill=_hex(style.ACCENT), anchor="mm")


def layers_card(levels: List[str], caption: str, out_dir: str, active: Optional[int] = None) -> str:
    """A hierarchy / stack drawn from its levels, top to bottom.

    Plain levels form a pyramid (progressively wider), the common way hierarchies are taught.
    'Name: detail' levels form a stack of near-full-width rows: the names in a column as wide
    as the longest name, the details beside them, wrapped onto two lines if needed, with the
    font shrinking before anything is cut. `active`: the level lit up, as in flow_card.
    """
    path = _cache_path(out_dir, "layers", tuple(levels), caption, active)
    if os.path.isfile(path):
        return path
    levels = levels[:MAX_DIAGRAM_STEPS]
    rows = [_LayerRow(*[part.strip() for part in level.partition(":")[::2]]) for level in levels]
    has_details = any(row.detail for row in rows)
    if has_details and len(rows) <= MAX_STACKED_ROWS:
        return _stacked_layers_card(rows, caption, path, active)
    pad, gap, header = 40, 14, (92 if caption else 0)
    avail = INNER_MAX_H - pad * 2 - header
    row_h = int(min(LAYER_ROW_MAX_H if has_details else 100, (avail - gap * (len(rows) - 1)) / len(rows)))
    height = pad * 2 + header + len(rows) * row_h + (len(rows) - 1) * gap

    card = Image.new("RGBA", (INNER_W, height), style.CARD_DARK + (255,))
    d = ImageDraw.Draw(card)
    accent = _hex(style.ACCENT)
    if caption:
        _draw_card_title(d, caption, pad)

    full_w = INNER_W - pad * 2
    narrowest = 0.86 if has_details else 0.55
    name_font = _layer_name_font(rows, row_h, int(full_w * narrowest) - 40) if has_details else None
    name_column_w = max(int(d.textlength(row.name, font=name_font)) for row in rows) if has_details else 0
    y = pad + header
    boxes = []
    for i, row in enumerate(rows):
        share = narrowest + (1 - narrowest) * i / max(1, len(rows) - 1) if len(rows) > 1 else 1.0
        width = int(full_w * share)
        left = (INNER_W - width) // 2
        boxes.append((left, y, left + width, y + row_h))
        shade = 46 + i * 8
        d.rounded_rectangle([left, y, left + width, y + row_h], radius=16,
                            fill=(shade, shade + 2, shade + 12), outline=accent, width=3)
        if has_details:
            _draw_layer_row(d, row, name_font, name_column_w, left, width, y, row_h, accent)
        else:
            font = _font_that_fits(row.name, "heavy", max(30, min(42, row_h // 2)), width - 40)
            d.text((INNER_W // 2, y + row_h // 2), row.name, font=font, fill=accent, anchor="mm")
        y += row_h + gap
    _light_up(card, boxes, active)
    return _save_card(card, path)


MAX_STACKED_ROWS = 4           # up to this many rows have room for a big name above its detail
STACKED_ROW_H = 112


def _stacked_layers_card(rows: List["_LayerRow"], caption: str, path: str, active: Optional[int]) -> str:
    """A short stack in large type: each level's name with its detail underneath."""
    pad, gap, header = 40, 14, (92 if caption else 0)
    height = pad * 2 + header + len(rows) * STACKED_ROW_H + (len(rows) - 1) * gap
    card = Image.new("RGBA", (INNER_W, height), style.CARD_DARK + (255,))
    d = ImageDraw.Draw(card)
    accent = _hex(style.ACCENT)
    center, text_w = INNER_W // 2, INNER_W - pad * 2 - 40
    if caption:
        _draw_card_title(d, caption, pad)
    y = pad + header
    boxes = []
    for i, row in enumerate(rows):
        boxes.append((pad, y, INNER_W - pad, y + STACKED_ROW_H))
        shade = 46 + i * 8
        d.rounded_rectangle([pad, y, INNER_W - pad, y + STACKED_ROW_H], radius=16,
                            fill=(shade, shade + 2, shade + 12), outline=accent, width=3)
        name_y = y + 36 if row.detail else y + STACKED_ROW_H // 2
        d.text((center, name_y), row.name, font=_font_that_fits(row.name, "heavy", 42, text_w),
               fill=accent, anchor="mm")
        d.text((center, y + 80), row.detail, font=_font_that_fits(row.detail, "text", 36, text_w),
               fill=(235, 235, 235), anchor="mm")
        y += STACKED_ROW_H + gap
    _light_up(card, boxes, active)
    return _save_card(card, path)


LAYER_ROW_MAX_H = 112          # tall enough for a two-line detail
LAYER_NAME_SHARE = 0.42        # the name column takes at most this share of a row
MIN_FONT = 22


class _LayerRow(NamedTuple):
    name: str
    detail: str


def _layer_name_font(rows: List["_LayerRow"], row_h: int, narrowest_row_w: int):
    """One heavy font for every name, small enough that the longest name fits its column."""
    longest = max((row.name for row in rows), key=len)
    return _font_that_fits(longest, "heavy", max(28, min(40, row_h // 2)), int(narrowest_row_w * LAYER_NAME_SHARE))


def _draw_layer_row(d: ImageDraw.ImageDraw, row: "_LayerRow", name_font, name_column_w: int, left: int,
                    width: int, y: int, row_h: int, accent) -> None:
    """The name on the left; the detail in a column that starts after the widest name."""
    name_x = left + 22
    detail_x = name_x + name_column_w + 26
    detail_w = left + width - 22 - detail_x
    d.text((name_x, y + row_h // 2), row.name, font=name_font, fill=accent, anchor="lm")
    if not row.detail:
        return
    font, lines = _wrapped_to_fit(row.detail, "text", max(24, min(32, row_h // 3 + 2)), detail_w, max_lines=2)
    line_h = font.size + 6
    top = y + row_h // 2 - line_h * len(lines) / 2 + line_h / 2
    for k, text in enumerate(lines):
        d.text((detail_x, top + k * line_h), text, font=font, fill=(235, 235, 235), anchor="lm")


def _font_that_fits(text: str, kind: str, size: int, max_w: int):
    """The largest font (from `size` down to MIN_FONT) in which `text` fits on one line of `max_w`."""
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    font = load_font(size, kind)
    while size > MIN_FONT and measure.textlength(text, font=font) > max_w:
        size -= 2
        font = load_font(size, kind)
    return font


def _wrapped_to_fit(text: str, kind: str, size: int, max_w: int, max_lines: int):
    """(font, lines): the largest font in which `text` wraps into `max_lines` lines of `max_w`;
    at the smallest size, the last line ends in an ellipsis if it still doesn't fit."""
    while True:
        font = load_font(size, kind)
        lines = _wrap(text, font, max_w)
        if len(lines) <= max_lines or size <= MIN_FONT:
            break
        size -= 2
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [_ellipsized(" ".join(lines[max_lines - 1:]), font, max_w)]
    return font, lines


def _ellipsized(text: str, font, max_w: int) -> str:
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    while text and measure.textlength(text + "…", font=font) > max_w:
        text = text[:-1].rstrip()
    return text + "…"


def title_pill(title: str, out_dir: str) -> str:
    """Rounded header pill with the reel title."""
    path = _cache_path(out_dir, "title", title)
    if os.path.isfile(path):
        return path
    max_text = style.FRAME_W - 260
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    for size in (48, 44, 40, 36):           # the whole title on one line, as large as fits
        font = load_font(size, "heavy")
        rows = _wrap(title.upper(), font, max_text)
        if len(rows) == 1:
            break
    rows = rows[:2]                         # still too long at 36: two rows
    row_height = font.size + 10
    width = int(max(measure.textlength(row, font=font) for row in rows)) + 90
    height = 92 + row_height * (len(rows) - 1)
    pill = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(pill)
    d.rounded_rectangle([0, 0, width - 1, height - 1], radius=46, fill=(12, 12, 16, 215),
                        outline=_hex(style.ACCENT), width=4)
    top = height // 2 - row_height * (len(rows) - 1) // 2
    for i, row in enumerate(rows):
        d.text((width // 2, top + i * row_height), row, font=font, fill=(255, 255, 255), anchor="mm")
    pill.save(path)
    return path
