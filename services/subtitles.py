"""
Word-pop karaoke subtitles (ASS format, burned in by FFmpeg's `ass` filter).

Each line is split into short chunks (~3 words, breaking after punctuation).
While a chunk is on screen, the word being spoken is coloured in the
speaker's colour and pops slightly larger.
"""

from typing import List

from config import reel_style as style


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


def _chunk(words) -> List[list]:
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= style.SUB_WORDS_PER_CHUNK or w.word[-1:] in ".?!,":
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


HEADER = f"""[Script Info]
ScriptType: v4.00+
WrapStyle: 1
ScaledBorderAndShadow: yes
PlayResX: {style.FRAME_W}
PlayResY: {style.FRAME_H}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{style.SUB_FONT},{style.SUB_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,7,3,5,70,70,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def write_karaoke_ass(lines, path: str) -> None:
    """lines: sequence of LineAudio (speaker, start, end, words with absolute times)."""
    pos = f"{{\\pos({style.FRAME_W // 2},{style.SUB_CENTER_Y})}}"
    pop = r"\fscx118\fscy118\t(0,90,\fscx108\fscy108)"
    events = []

    for li, line in enumerate(lines):
        if not line.words:
            continue
        color = _ass_color(style.SPEAKER_COLORS.get(line.speaker, style.DEFAULT_SPEAKER_COLOR))
        next_line_start = lines[li + 1].start if li + 1 < len(lines) else line.end + 0.5
        chunks = _chunk(line.words)

        for ci, chunk in enumerate(chunks):
            chunk_end = (chunks[ci + 1][0].start if ci + 1 < len(chunks)
                         else min(line.end + 0.15, next_line_start))
            for wi, word in enumerate(chunk):
                start = word.start
                end = chunk[wi + 1].start if wi + 1 < len(chunk) else chunk_end
                if end - start < 0.02:
                    continue
                text = " ".join(
                    f"{{\\1c{color}{pop}}}{_escape(w.word.upper())}{{\\r}}" if k == wi else _escape(w.word.upper())
                    for k, w in enumerate(chunk)
                )
                events.append(f"Dialogue: 0,{_timestamp(start)},{_timestamp(end)},Sub,,0,0,0,,{pos}{text}")

    with open(path, "w", encoding="utf-8") as f:
        f.write(HEADER + "\n".join(events) + "\n")
