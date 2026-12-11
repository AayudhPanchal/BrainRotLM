"""
The cast: every character the reels can use, in one place.

A character is everything the pipeline needs to put them on screen:

    persona   how the script writer plays them
    voice     how they sound (a designed voice, or an authorised recording)
    look      how the animated rig draws them, unless they have a picture (config/avatars.py)
    color     their caption / accent colour

Add a character by writing a Character and listing it under its show in ROSTER, at the
bottom of this file. It then appears in the menu; nothing else needs to change.

Voices. A VoiceSpec with only `design` gets a brand-new synthetic voice: Qwen3-TTS
VoiceDesign creates it once from the text description, the clip is saved to
public/media/voices/designed/<key>.wav, and every line after that is cloned from it,
so the voice stays the same across reels. To use a real recording instead, set
`reference_wav` and `reference_text`. Only use a recording you have the right to
use, such as your own voice or a voice actor who agreed to it. Never point it at
clips of actors from films or TV shows.

Characters from a show (The Office) are played through their personalities and
writing, with designed voices: no actor's voice is copied.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

RGB = Tuple[int, int, int]

VOICE_DIR = "public/media/voices/designed"


@dataclass(frozen=True)
class VoiceSpec:
    design: str                           # natural-language voice description for VoiceDesign
    sample_text: str                      # what the designed reference clip says (its transcript)
    reference_wav: Optional[str] = None   # an authorised recording; replaces the designed voice
    reference_text: Optional[str] = None  # transcript of reference_wav
    deepen_semitones: float = 0.0         # play every line this much lower (and slower)
    pace: float = 2.7                     # words per second the designed voice should speak at
    pitch_hz: Optional[Tuple[float, float]] = None   # the designed voice's typical pitch should be in this range


@dataclass(frozen=True)
class Look:
    """What the animated rig draws. Colours are RGB; styles are names the rig knows."""
    skin: RGB
    hair: RGB
    hair_style: str                 # "swoop", "center_part", "flat_top", "curly", "receding", "tousled", "neat", "long"
    shirt: RGB
    jacket: Optional[RGB] = None    # None: shirt sleeves, no suit jacket
    tie: Optional[RGB] = None
    outfit: str = "suit"            # what a jacket is drawn as: "suit", "hoodie", "cardigan"
    glasses: bool = False
    mustache: bool = False
    lashes: bool = False
    pocket_pens: bool = False       # a breast pocket with pens, on shirt sleeves
    eye_color: RGB = (60, 45, 35)
    head_width: float = 1.0         # relative head shape: >1 wider, <1 narrower
    head_height: float = 1.0

    @property
    def sleeve(self) -> RGB:
        return self.jacket or self.shirt


@dataclass(frozen=True)
class Character:
    key: str
    name: str
    tagline: str                    # who they are in a few words, for the menu
    persona: str
    color: str                      # RRGGBB, used for captions and accents
    voice: VoiceSpec
    look: Optional[Look] = None     # None: shown as a speaker plate (services/speaker_plates.py)
    catchphrases: List[str] = field(default_factory=list)
    figure: bool = False            # drawn by services/figures.py instead of from a Look
    words_per_second: float = 2.7   # measured, pauses included: how much they can say in a reel
    sits_on: Optional[str] = None   # perched on this character's head (services/perched_stage.py)

    @property
    def is_drawn(self) -> bool:
        return self.figure or self.look is not None

    @property
    def voice_path(self) -> str:
        return self.voice.reference_wav or f"{VOICE_DIR}/{self.key}.wav"

    @property
    def voice_transcript(self) -> str:
        return self.voice.reference_text or self.voice.sample_text


# ---------------------------------------------------------------------------
# Built-in original characters.
# ---------------------------------------------------------------------------

REX = Character(
    key="rex",
    name="Rex",
    tagline="sunny hype-man, wrong about everything",
    persona=(
        "Rex Bramley: a sunny serial entrepreneur who runs a doomed smoothie truck "
        "called Blended Learning. Confidently wrong about everything, he hears any "
        "topic as a smoothie flavour, a startup pitch or a get-rich scheme, brags about "
        "his only investor (his grandmother, who wants her money back), gets hyped way "
        "too fast, and tries to sell the idea the second he finally understands it."
    ),
    color="FF8A65",
    voice=VoiceSpec(
        design=(
            "A young American man in his late twenties with a bright, springy, "
            "slightly raspy tenor voice. Fast, sunny and over-caffeinated, with big "
            "swoops in pitch and a grin you can hear, like a street vendor who truly "
            "believes his terrible product will change your life."
        ),
        sample_text=(
            "Okay, okay, hear me out, because this one is going to make us rich. It's "
            "a smoothie, but for your brain. You drink it, and boom, you know things! "
            "What things? Great question, I have not worked that part out yet. My "
            "grandmother already invested forty dollars, and she would really like it "
            "back, so please, try the mango."
        ),
    ),
    look=Look(
        skin=(246, 205, 172), hair=(196, 92, 40), hair_style="curly", outfit="hoodie",
        shirt=(255, 214, 92), jacket=(22, 150, 152),
        eye_color=(58, 110, 70), head_width=1.06, head_height=0.94,
    ),
    catchphrases=["Put it on the truck!", "Grandma, we're rich!", "That's a smoothie flavour!"],
)

OTTO = Character(
    key="otto",
    name="Otto",
    tagline="tired night-shift technician",
    persona=(
        "Otto Kranz: a night-shift data-centre technician, thirty years on the job and "
        "permanently tired. Dry, unhurried and quietly kind, he explains things through "
        "his ferret Packet, the broken vending machine on floor two, or disasters he "
        "has cleaned up at four in the morning. Nothing surprises him any more. His "
        "put-downs are gentle and devastating, and he is ALWAYS technically accurate."
    ),
    color="4DD0B5",
    voice=VoiceSpec(
        design=(
            "A man in his late fifties with a low, warm, gravelly bass voice. Dry, "
            "weary and unimpressed, with a relaxed but clear conversational pace and "
            "small amused drops in pitch, like a night watchman who has seen "
            "everything twice and found it mildly funny both times."
        ),
        sample_text=(
            "Well, I've been on the night shift for thirty years, and I can tell you "
            "that is not how any of this works. Last winter somebody unplugged a whole "
            "building to charge a scooter. I fixed it at four in the morning, with a "
            "spoon. My ferret watched. She was disappointed in all of us. So sit down, "
            "have some coffee, and I'll explain it properly."
        ),
    ),
    look=Look(
        skin=(166, 118, 84), hair=(206, 208, 212), hair_style="receding", outfit="cardigan",
        shirt=(244, 236, 216), jacket=(92, 62, 112), mustache=True,
        eye_color=(52, 36, 26), head_width=1.0, head_height=1.04,
    ),
    catchphrases=["Packet, don't look.", "I've been awake since Tuesday.", "I'm on my break."],
)

# ---------------------------------------------------------------------------
# The Office, as fan-parody characters: personalities and writing from the
# show; voices designed from scratch; drawn by the rig, not from the actors.
# ---------------------------------------------------------------------------

MICHAEL = Character(
    key="michael",
    name="Michael",
    tagline="the boss, confidently wrong",
    persona=(
        "Michael Scott: Regional Manager of Dunder Mifflin Scranton, who thinks he "
        "is the world's best boss and the funniest man alive. Desperate to be liked, "
        "confidently wrong, mispronounces and misuses big words, turns every idea "
        "into a story about himself, Jan, Toby (whom he hates), his World's Best Boss "
        "mug or his screenplay Threat Level Midnight. Says \"that's what she said\" "
        "at the worst moment, gets hyped way too fast, then sincerely moved when he "
        "finally gets it, and claims he knew it all along."
    ),
    color="4FC3F7",
    voice=VoiceSpec(
        pitch_hz=(105, 150),
        design=(
            "A middle-aged American man of about forty-five with a full adult male voice in the "
            "low-to-middle range, never high or boyish. Smooth and slightly nasal, like a paper "
            "salesman who believes he is a gifted entertainer: self-satisfied and overly sincere, "
            "pausing for laughs that do not come, trailing off when he loses his point, then "
            "rushing back in with sudden delight."
        ),
        sample_text=(
            "Okay, so, people come to me for wisdom. And I tell them, wisdom is like soup. It's "
            "warm, it's... it's free at some restaurants, and everybody wants it. I don't know who "
            "decided I was the smart one here. I mean, I did. I decided that. But nobody argued, "
            "and that is called respect. Anyway, who wants to see me juggle?"
        ),
    ),
    look=Look(
        skin=(238, 196, 164), hair=(52, 38, 30), hair_style="swoop",
        shirt=(238, 242, 248), jacket=(40, 52, 82), tie=(42, 92, 170),
        eye_color=(84, 60, 38), head_width=0.98, head_height=1.06,
    ),
    catchphrases=["That's what she said!", "I am Beyoncé, always.", "No, God, no, God please no!"],
)

DWIGHT = Character(
    key="dwight",
    name="Dwight",
    tagline="intense know-it-all",
    persona=(
        "Dwight Schrute: Assistant to the Regional Manager, top salesman, volunteer "
        "sheriff's deputy and beet farmer at Schrute Farms. Intense, humourless and "
        "absolutely certain, corrects people with \"False.\" and opens facts with "
        "\"Question:\" or \"Fact:\". Brings in bears, beets, Battlestar Galactica, "
        "karate, survival skills and his cousin Mose. Loyal to Michael but cannot "
        "stand being wrong, and is ALWAYS technically accurate about the topic."
    ),
    color="FFD54F",
    voice=VoiceSpec(
        pitch_hz=(95, 130),
        design=(
            "An American man in his late thirties with a firm, low, tense voice. Rigid and severe, "
            "with hard consonants and clipped, military sentences, delivered at a steady pace with "
            "total conviction and no trace of humour, hardening with intensity on the important "
            "word, like a drill instructor explaining farm equipment."
        ),
        sample_text=(
            "Wrong. There are only two ways to leave a burning barn, and you just described "
            "neither of them. First, you secure the goats. Second, you leave through the nearest "
            "exit, in order of seniority. I have rehearsed this every Sunday for eleven years. "
            "Do I sleep well? No. I sleep correctly. There is a difference, and it will save you."
        ),
    ),
    look=Look(
        skin=(240, 206, 176), hair=(120, 84, 48), hair_style="center_part",
        shirt=(222, 184, 84), tie=(92, 70, 46),
        glasses=True, pocket_pens=True, eye_color=(70, 64, 48), head_width=0.94, head_height=1.1,
    ),
    catchphrases=["False.", "Question:", "Bears. Beets. Battlestar Galactica."],
)

JIM = Character(
    key="jim",
    name="Jim",
    tagline="dry prankster",
    persona=(
        "Jim Halpert: a paper salesman coasting through the day, dry and quick. Understands more "
        "than he lets on, explains things as if setting up a prank, and answers absurd claims "
        "by calmly agreeing and making them worse. Underplays everything; never shouts."
    ),
    color="81C784",
    voice=VoiceSpec(
        pitch_hz=(95, 140),
        design=(
            "An American man around thirty with a relaxed, warm mid-range voice. Dry, amused and "
            "understated, with an easy conversational pace and a half-smile in every sentence."
        ),
        sample_text=(
            "So, quick question. Who told everyone the printer can hear them? Because half the "
            "office is whispering, and I have to be honest, it's the most peaceful morning we've "
            "ever had. I might let it run until Friday. I even left it a little thank-you card."
        ),
    ),
    look=Look(
        skin=(244, 206, 178), hair=(98, 66, 42), hair_style="tousled",
        shirt=(176, 204, 236), tie=(38, 46, 74),
        eye_color=(86, 110, 84), head_width=0.94, head_height=1.06,
    ),
)

PAM = Character(
    key="pam",
    name="Pam",
    tagline="kind and quietly funny",
    persona=(
        "Pam Beesly: the receptionist and an artist. Warm, observant and quietly funny, she turns "
        "any idea into a simple picture or an office errand. Kind to the confused, but lands the "
        "sharpest line in the room almost under her breath."
    ),
    color="F48FB1",
    voice=VoiceSpec(
        pitch_hz=(170, 230),
        design=(
            "An American woman around thirty with a soft, warm, clear voice. Friendly and a little "
            "wry, with a gentle conversational pace that turns playful when she makes a joke."
        ),
        sample_text=(
            "Okay, so I drew a little map to explain it. This circle is you, and this circle is "
            "the meeting you forgot about. They're really close together, see? I also drew a tiny "
            "door, in case you'd like to run. Nobody has used it yet, but I'm hopeful."
        ),
    ),
    look=Look(
        skin=(250, 216, 194), hair=(166, 98, 56), hair_style="long", outfit="cardigan", lashes=True,
        shirt=(250, 244, 246), jacket=(226, 140, 164),
        eye_color=(84, 120, 96), head_width=0.94, head_height=1.0,
    ),
)

OSCAR = Character(
    key="oscar",
    name="Oscar",
    tagline="smug accountant",
    persona=(
        "Oscar Martinez: a senior accountant, precise, well-read and a touch smug. Gives the "
        "correct explanation with numbers and budgets, starts sentences with a patient sigh, and "
        "cannot resist a small correction. ALWAYS technically accurate."
    ),
    color="B39DDB",
    voice=VoiceSpec(
        pitch_hz=(110, 155),
        design=(
            "An American man in his late thirties with a smooth, articulate tenor voice. Measured, "
            "educated and faintly exasperated, pronouncing every word carefully, like a patient "
            "teacher on the last day of term."
        ),
        sample_text=(
            "Let me put it this way. If you spend forty dollars on snacks and earn nothing, that "
            "is not an investment, that is lunch. I made a spreadsheet to explain it, with two "
            "columns. I kept it to two columns on purpose. Please stop adding a column for luck."
        ),
    ),
    look=Look(
        skin=(206, 156, 116), hair=(30, 26, 26), hair_style="neat",
        shirt=(214, 204, 236), jacket=(78, 80, 92), tie=(104, 74, 148),
        eye_color=(56, 38, 26), head_width=1.0, head_height=1.0,
    ),
)

CREED = Character(
    key="creed",
    name="Creed",
    tagline="unsettling, no one knows his job",
    persona=(
        "Creed Bratton: quality assurance, though even he is not sure. Calm and cheerful, he "
        "explains things through a past nobody should ask about: aliases, missing evidence, "
        "his time on the run. His facts about the topic are accurate; how he learned them never is fine."
    ),
    color="BCAAA4",
    voice=VoiceSpec(
        pitch_hz=(85, 130),
        design=(
            "An American man in his late sixties with a dry, raspy, weathered voice. Calm, friendly "
            "and unhurried, saying alarming things as if they were small talk about the weather."
        ),
        sample_text=(
            "They asked me what I do here, and I told them the truth. I have no idea. I come in, "
            "I sit down, somebody hands me soup. I've had four names and three of them still get "
            "mail. Is that my chair? It is now. Nice talking to you. You were never here."
        ),
    ),
    look=Look(
        skin=(238, 194, 168), hair=(206, 206, 204), hair_style="receding",
        shirt=(40, 62, 84), jacket=(46, 44, 46),
        eye_color=(92, 116, 136), head_width=1.0, head_height=1.04,
    ),
)

STONE = Character(
    key="stone",
    name="Stone Head",
    tagline="deadpan statue, always right",
    persona=(
        "The Stone Head: an ancient statue on a hill who has watched people for centuries and is "
        "surprised by nothing. Flat, dry and patient: speaks in short plain sentences, and every "
        "answer teaches one concrete thing, accurately, before quietly insulting the question."
    ),
    color="CFD8DC",
    voice=VoiceSpec(
        pitch_hz=(60, 95),
        pace=2.2,
        deepen_semitones=1,
        design=(
            "An ancient giant with an extremely deep, gravelly bass voice, like boulders grinding. "
            "Slow, flat and completely unimpressed, with no emotion at all and long, dry pauses, "
            "as if he has heard every question before and liked none of them."
        ),
        sample_text=(
            "I have stood on this hill for seven hundred years. I have seen storms. I have seen "
            "ships. Yesterday, a man asked me to smile for a photograph. I did not. He said it "
            "was the best picture of his trip. People are strange. The goats are better company."
        ),
    ),
    figure=True,
    words_per_second=2.3,
)

GULL = Character(
    key="gull",
    name="Seagull",
    tagline="panicky bird",
    persona=(
        "The Seagull: a frantic bird who lives on the Stone Head. Believes everything it reads, "
        "panics or celebrates at full volume, and always draws the worst possible conclusion."
    ),
    color="FFB74D",
    voice=VoiceSpec(
        pitch_hz=(210, 330),
        pace=3.2,
        design=(
            "A tiny, frantic cartoon bird with a high, squawky, nasal voice. Over-caffeinated and "
            "breathless, cracking with excitement, swinging wildly between panic and triumph, "
            "shouting every sentence like breaking news."
        ),
        sample_text=(
            "Oh my gosh, oh my gosh, did you see that? Somebody dropped a chip! A whole chip! I "
            "ate it! And then I ate the bag! Was that wrong? I feel amazing! I can taste colours! "
            "Wait, is that another chip? That's a shoe! I'm eating the shoe!"
        ),
    ),
    figure=True,
    sits_on="stone",
)

# The menu: every character, under the show they come from.
ROSTER: Dict[str, List[Character]] = {
    "The Office": [MICHAEL, DWIGHT, JIM, PAM, OSCAR, CREED],
    "Stone Head and Seagull": [STONE, GULL],
    "Rex and Otto": [REX, OTTO],
}
CHARACTERS: Dict[str, Character] = {c.key: c for members in ROSTER.values() for c in members}
DEFAULT_CAST: List[str] = ["michael", "dwight"]   # the first one asks, the rest explain
MAX_CAST = 2                                      # a reel is two people talking, or one narrating
DEFAULT_SPEAKER_COLOR = "FFE14D"


def character(key: str) -> Character:
    if key not in CHARACTERS:
        raise KeyError(f"Unknown character {key!r}. Available: {', '.join(CHARACTERS)}")
    return CHARACTERS[key]


def check_cast_size(cast: List[str]) -> None:
    if len(cast) > MAX_CAST:
        raise ValueError(f"A reel has at most {MAX_CAST} characters, not {len(cast)}: {', '.join(cast)}")


def speaker_color(key: str) -> str:
    return CHARACTERS[key].color if key in CHARACTERS else DEFAULT_SPEAKER_COLOR
