"""
Word-timed captions (ASS format, burned in by FFmpeg's `ass` filter).

Each line is split into short chunks (a few words, breaking after punctuation).
While a chunk is on screen, the word being spoken stands out; how it stands out
is the caption style's `highlight` (styles live in config/reel_style.py):

    pop     the spoken word in the highlight colour, briefly scaled up
    bounce  one word at a time that bounces in
    box     the spoken word on a solid box in the highlight colour
    glow    the chunk glows in the highlight colour; the spoken word bright, the rest dimmed

Key terms (the scene plan's `emphasis`) are always in the style's keyword colour, and pop
bigger when spoken, so the words that carry the idea stand out on screen.
"""

from typing import FrozenSet, List, NamedTuple, Optional

from config.characters import speaker_color
from config import reel_style as style
from config.reel_style import CaptionStyle
from core.scene_plan import normalize_word

POP = r"\fscx118\fscy118\t(0,90,\fscx108\fscy108)"
KEY_POP = r"\fscx132\fscy132\t(0,110,\fscx116\fscy116)"
BOUNCE = r"\fscx60\fscy60\t(0,80,\fscx118\fscy118)\t(80,160,\fscx100\fscy100)"
HIDDEN = r"\alpha&HFF&"
VISIBLE = r"\alpha&H00&"
DIMMED = r"\alpha&H70&"
BOX_TEXT_COLOR = "&H00111111&"
WHITE = "&H00FFFFFF&"
ROW_CAPACITY = 1600         # letters on a row x font size: 20 letters at size 80


class Word(NamedTuple):
    text: str
    key: bool       # one of the line's key terms


class Layer(NamedTuple):
    """One ASS event's worth of styled text. Higher layers draw on top."""
    layer: int
    style: str
    text: str


def write_captions(lines, path: str, captions: str, center_y: int, scenes: Optional[list] = None) -> None:
    """Write an ASS file for `lines` (LineAudio: speaker, start, end, timed words).

    captions: a name from reel_style.CAPTION_STYLES. center_y: vertical centre of the captions.
    scenes: the scene plan of each line; its `emphasis` picks the key terms to colour.
    """
    if captions not in style.CAPTION_STYLES:
        raise ValueError(f"unknown caption style {captions!r}; choose from {list(style.CAPTION_STYLES)}")
    caption_style = style.CAPTION_STYLES[captions]
    position = f"{{\\pos({style.FRAME_W // 2},{center_y})}}"
    events = []

    emphasis = [frozenset(scene.emphasis) for scene in scenes] if scenes else [frozenset()] * len(lines)
    keyword = _ass_color(caption_style.keyword_color)
    for start, end, words, spoken, color in _moments(lines, caption_style, emphasis):
        for layer in _highlight(caption_style, words, spoken, color, keyword):
            events.append(f"Dialogue: {layer.layer},{_timestamp(start)},{_timestamp(end)},"
                          f"{layer.style},,0,0,0,,{position}{layer.text}")

    with open(path, "w", encoding="utf-8") as f:
        f.write(_header(caption_style) + "\n".join(events) + "\n")


def _moments(lines, caption_style: CaptionStyle, emphasis: List[FrozenSet[str]]):
    """Yield (start, end, chunk words, index of the spoken word, highlight colour)
    for every moment a word is being spoken."""
    for li, line in enumerate(lines):
        if not line.words:
            continue
        color = _ass_color(caption_style.highlight_color
                           or speaker_color(line.speaker))
        next_line_start = lines[li + 1].start if li + 1 < len(lines) else line.end + 0.5
        chunks = _chunk(line.words, caption_style.words_on_screen, _letters_per_row(caption_style))

        for ci, chunk in enumerate(chunks):
            chunk_end = (chunks[ci + 1][0].start if ci + 1 < len(chunks)
                         else min(line.end + 0.15, next_line_start))
            words = [Word(_escape(w.word.upper()), normalize_word(w.word) in emphasis[li]) for w in chunk]
            for wi, word in enumerate(chunk):
                end = chunk[wi + 1].start if wi + 1 < len(chunk) else chunk_end
                if end - word.start >= 0.02:
                    yield word.start, end, words, wi, color


def _highlight(caption_style: CaptionStyle, words: List[Word], spoken: int, color: str,
               keyword: str) -> List[Layer]:
    highlights = {"pop": _pop, "bounce": _bounce, "box": _box, "glow": _glow}
    return highlights[caption_style.highlight](words, spoken, color, keyword)


def _keyword(word: Word, keyword: str) -> str:
    """A word that is not being spoken: key terms in the keyword colour, the rest plain."""
    return f"{{\\1c{keyword}}}{word.text}{{\\r}}" if word.key else word.text


def _pop(words, spoken, color, keyword) -> List[Layer]:
    def styled(i: int, word: Word) -> str:
        if i != spoken:
            return _keyword(word, keyword)
        if word.key:
            return f"{{\\1c{keyword}{KEY_POP}}}{word.text}{{\\r}}"
        return f"{{\\1c{color}{POP}}}{word.text}{{\\r}}"
    return [Layer(0, "Sub", " ".join(styled(i, w) for i, w in enumerate(words)))]


def _bounce(words, spoken, color, keyword) -> List[Layer]:
    word = words[spoken]
    return [Layer(0, "Sub", f"{{\\1c{keyword if word.key else color}{BOUNCE}}}{word.text}")]


def _box(words, spoken, color, keyword) -> List[Layer]:
    """BorderStyle 3 draws a box behind every word, so the box layer shows only the
    spoken word; the plain layer on top shows the others. Spaces stay outside the box."""
    boxed = [f"{{{VISIBLE}\\3c{keyword if w.key else color}\\1c{BOX_TEXT_COLOR}}}{w.text}{{{HIDDEN}}}"
             if i == spoken else w.text for i, w in enumerate(words)]
    plain = [f"{{{HIDDEN}}}{w.text}{{\\r}}" if i == spoken else _keyword(w, keyword) for i, w in enumerate(words)]
    return [Layer(0, "Box", f"{{{HIDDEN}}}" + " ".join(boxed)),
            Layer(1, "Sub", " ".join(plain))]


def _glow(words, spoken, color, keyword) -> List[Layer]:
    halo = f"{{\\3c{color}\\bord12\\blur10\\1a&HFF&}}" + " ".join(w.text for w in words)
    lit = []
    for i, word in enumerate(words):
        alpha = VISIBLE if i == spoken or word.key else DIMMED
        fill = keyword if word.key else WHITE
        lit.append(f"{{{alpha}\\1c{fill}}}{word.text}")
    return [Layer(0, "Sub", halo),
            Layer(1, "Sub", f"{{\\3c{color}}}" + " ".join(lit))]


def _letters_per_row(caption_style: CaptionStyle) -> int:
    """About how many letters fit on one row, with room for the spoken word to pop."""
    return ROW_CAPACITY // caption_style.size


def _chunk(words, size: int, max_letters: int) -> List[list]:
    """Groups of up to `size` words that stay on one row, breaking after punctuation."""
    chunks, current = [], []
    for w in words:
        if current and len(" ".join(x.word for x in [*current, w])) > max_letters:
            chunks.append(current)
            current = []
        current.append(w)
        if len(current) >= size or w.word[-1:] in ".?!,":
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def _header(caption_style: CaptionStyle) -> str:
    def style_line(name: str, border_style: int, outline: float, shadow: float) -> str:
        cs = caption_style
        return (f"Style: {name},{cs.font},{cs.size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,"
                f"-1,0,0,0,100,100,{cs.letter_spacing},0,{border_style},{outline},{shadow},5,70,70,0,1")

    styles = [style_line("Sub", border_style=1, outline=caption_style.outline, shadow=caption_style.shadow)]
    if caption_style.highlight == "box":
        styles.append(style_line("Box", border_style=3, outline=14, shadow=0))
    return f"""[Script Info]
ScriptType: v4.00+
WrapStyle: 1
ScaledBorderAndShadow: yes
PlayResX: {style.FRAME_W}
PlayResY: {style.FRAME_H}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{chr(10).join(styles)}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ass_color(rgb_hex: str) -> str:
    """'RRGGBB' -> ASS '&H00BBGGRR'."""
    r, g, b = rgb_hex[0:2], rgb_hex[2:4], rgb_hex[4:6]
    return f"&H00{b}{g}{r}".upper()


def _timestamp(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape(word: str) -> str:
    return word.replace("\\", "").replace("{", "(").replace("}", ")")
