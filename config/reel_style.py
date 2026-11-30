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
    1090   │    KARAOKE SUBTITLES   │
    1200   │ [speaker]              │  active speaker (avatar)
           │  (Instagram caption)   │
    1920   └────────────────────────┘
"""

FRAME_W, FRAME_H, FPS = 1080, 1920, 30

# --- Layout -----------------------------------------------------------------
HEADER_CENTER_Y = 175
CARD_TOP = 260
CARD_W = 940            # every card is rendered to this width (incl. shadow)
CARD_MAX_H = 720
SUB_CENTER_Y = 1090
SPRITE_BOTTOM = 1840    # feet sit under Instagram's caption; faces stay clear
SPRITE_AVATAR_SIZE = 580   # avatar fits in this square
SPRITE_SIDE_MARGIN = {"left": 30, "right": 110}  # right side clears IG's action icons

# --- Background footage ---------------------------------------------------------
# The 9:16 crop of 640x360 gameplay is only 202 px wide, so it's upscaled ~5x.
# Denoise compression blocks before upscaling, then contrast-adaptive sharpen.
# (Higher-resolution footage in public/media/videos is the real fix.)
BACKGROUND_CLEANUP = "hqdn3d=2:1.5:4:3"
BACKGROUND_SHARPEN = "cas=0.6"

# --- Motion -----------------------------------------------------------------
CARD_SLIDE_SECONDS = 0.30     # cards swipe in from the right
SPRITE_SLIDE_SECONDS = 0.18   # speakers pop up from below
TALK_BOB_PX = 10              # head lift per spoken word (motion follows the voice)
SHAKE_EMOTIONS = {"shocked", "excited", "annoyed"}
MOUTH_FLAPS_PER_SECOND = 7.0  # cartoon lip-flap rate while a word is spoken

# Mouth centre (x, y) and width in each avatar PNG's own pixels (500x500 source),
# used to draw the open-mouth frame for lip-flap. Characters not listed don't flap.
MOUTHS = {
    "michael": (251, 222, 58),
    "dwight":  (262, 198, 30),
    "jim":     (240, 186, 40),
    "creed":   (261, 250, 38),
}

# --- Colours (RGB hex) --------------------------------------------------------
SPEAKER_COLORS = {
    "michael": "4FC3F7",
    "dwight": "FFD54F",
    "jim": "81C784",
    "creed": "FF8A80",
}
DEFAULT_SPEAKER_COLOR = "FFE14D"
ACCENT = "FFD54F"             # keypoint headline / header accent
CARD_DARK = (24, 24, 30)
CARD_LIGHT = (255, 255, 255)
CODE_STYLE = "monokai"
CODE_HIGHLIGHT = "#6B5F1A"    # background of highlighted code lines

# --- Subtitles ------------------------------------------------------------------
SUB_FONT = "Arial Black"
SUB_SIZE = 80
SUB_WORDS_PER_CHUNK = 3

# --- Audio ----------------------------------------------------------------------
MUSIC_DIR = "public/media/music"   # drop .mp3/.wav files here to enable music
MUSIC_VOLUME = 0.14
SFX_VOLUME = 0.10          # card whoosh: felt more than heard
LOUDNESS_LUFS = -14        # final mix loudness (Instagram / TikTok playback level)
