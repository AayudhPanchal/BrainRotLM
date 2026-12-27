"""
Visual style and layout for dialogue reels — the one place to tweak the look.

All coordinates are for a 1080x1920 (9:16) frame. Instagram overlays its own
UI on Reels (top bar, caption + buttons at the bottom, action icons on the
right), so anything the viewer must read stays inside the "safe" band.

    y=0    ┌────────────────────────┐
           │  (Instagram top bar)   │
    ~175   │     [ TITLE HEADER ]   │
    260    │ ┌────────────────────┐ │
           │ │   visual card      │ │  image / code / keypoint
    ≤980   │ └────────────────────┘ │
    1090   │    CAPTIONS            │
    1200   │ [both characters]      │  animated cast; the speaker steps forward
           │  (Instagram caption)   │
    1920   └────────────────────────┘

That is the classic layout; the split layout is described at LAYOUTS below.
"""

from dataclasses import dataclass
from typing import Optional

FRAME_W, FRAME_H, FPS = 1080, 1920, 30

# --- Layout -----------------------------------------------------------------
CARD_W = 940            # every card is rendered to this width (incl. shadow)
CARD_MAX_H = 720

# --- Layouts (--layout) ---------------------------------------------------------
@dataclass(frozen=True)
class Layout:
    title_y: int                    # vertical centre of the title pill
    card_top: int
    card_bottom: int
    center_card: bool               # False: cards hang from card_top
    captions_y: int                 # vertical centre of the captions
    split_y: Optional[int] = None   # gameplay starts here; None = gameplay fills the frame


# classic: gameplay fills the frame and cards float over it.
# tall:    short cards and captions up high, leaving the rest of the frame to tall characters.
# split:   a dark explainer panel on top holds the title and the card; gameplay fills
#          the bottom half, where the speaker stands; captions sit just under the seam.
#          Its 1080x960 gameplay crop is upscaled ~2.7x instead of ~5x, so it is sharper (the default, D62).
LAYOUTS = {
    "classic": Layout(title_y=175, card_top=260, card_bottom=980, center_card=False, captions_y=1090),
    "split":   Layout(title_y=160, card_top=226, card_bottom=952, center_card=True, captions_y=1060, split_y=960),
    "tall":    Layout(title_y=175, card_top=260, card_bottom=720, center_card=False, captions_y=770),
}
DEFAULT_LAYOUT = "split"
SPLIT_PANEL_COLOR = "0x14161c"
SPLIT_SEAM_PX = 8             # accent bar between the panel and the gameplay

# --- Background footage---------------------------------------------------------
# The 9:16 crop of 640x360 gameplay is only 202 px wide, so it's upscaled ~5x.
# Denoise compression blocks before upscaling, then contrast-adaptive sharpen.
# (Higher-resolution footage in public/media/videos is the real fix.)
BACKGROUND_CLEANUP = "hqdn3d=2:1.5:4:3"
BACKGROUND_SHARPEN = "cas=0.6"
BACKGROUND_GRADE = "eq=brightness=0.02:gamma=1.2:saturation=1.15"   # lifts dark shadows

# --- Motion -----------------------------------------------------------------
CARD_SLIDE_SECONDS = 0.30     # cards swipe in from the right
ZOOM_AMOUNT, ZOOM_SECONDS = 0.07, 0.5      # the whole picture jumps in on a big line, then settles
# Character motion (stepping forward, lip-sync, gestures) is in services/character_animator.py.

# --- Cast on screen (--presence) ------------------------------------------------------
# animated: drawn by the rig (needs a Look for every character)
# plates:   animated name plates with a live waveform (services/speaker_plates.py)
PRESENCES = ("animated", "plates")
DEFAULT_PRESENCE = "animated"

# --- Colours (RGB hex); each speaker's own colour is in config/characters.py ---
ACCENT = "FFD54F"             # keypoint headline / header accent
CARD_DARK = (24, 24, 30)
CARD_LIGHT = (255, 255, 255)
CODE_STYLE = "monokai"
CODE_HIGHLIGHT = "#6B5F1A"    # background of highlighted code lines

# --- Captions (--captions) -------------------------------------------------------
@dataclass(frozen=True)
class CaptionStyle:
    font: str
    size: int
    words_on_screen: int
    outline: float
    shadow: float
    letter_spacing: float
    highlight: str                          # how the spoken word stands out: pop | bounce | box | glow
    highlight_color: Optional[str] = None   # RRGGBB; None = the speaker's colour
    keyword_color: str = "69F0AE"           # RRGGBB of the line's key terms (the scene plan's emphasis)


CAPTION_STYLES = {
    # 3 words; the spoken word in the speaker's colour, popping larger
    "karaoke":      CaptionStyle("Arial Black", 80, 3, outline=7, shadow=3, letter_spacing=1, highlight="pop"),
    # one huge word at a time that bounces in
    "bold_pop":     CaptionStyle("Arial Black", 128, 1, outline=10, shadow=4, letter_spacing=2, highlight="bounce"),
    # 3 words; the spoken word on a solid box in the speaker's colour
    "tiktok_blast": CaptionStyle("Arial Black", 84, 3, outline=6, shadow=0, letter_spacing=0, highlight="box"),
    # 3 words glowing in the speaker's colour; the spoken word bright, the rest dimmed
    "neon":         CaptionStyle("Arial Black", 82, 3, outline=3, shadow=0, letter_spacing=1, highlight="glow"),
    # meme captions: Impact font, the spoken word in yellow
    "impact":       CaptionStyle("Impact", 112, 3, outline=6, shadow=2, letter_spacing=1, highlight="pop",
                                 highlight_color="FFFF00"),
}
DEFAULT_CAPTIONS = "karaoke"

# --- Audio ----------------------------------------------------------------------
MUSIC_DIR = "public/media/music"   # your own tracks; without any, a beat is composed (services/music.py)
MUSIC_VOLUME = 0.14
SFX_VOLUME = 0.10          # card whoosh: felt more than heard
POP_VOLUME = 0.22          # soft pop when the next speaker steps forward
BOOM_VOLUME = 0.35         # deep hit under a shocked line
LOUDNESS_LUFS = -14        # final mix loudness (Instagram / TikTok playback level)
