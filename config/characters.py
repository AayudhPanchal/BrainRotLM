"""
The cast: every character the reels can use, in one place.

A character is everything the pipeline needs to put them on screen:

    persona   how they talk, for the script's tone step (never props or stories: a small model puts those in
              every line), with ways_of_saying: plain sentences and how this character says them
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

Characters from a show (The Office) are played through their way of talking, with designed voices: no actor's voice is copied.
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
    ways_of_saying: List[Tuple[str, str]] = field(default_factory=list)   # (a plain sentence, how they say it)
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
        "a sunny salesman who thinks everything is about to make him rich. He talks like an advert, "
        "rounds every guess up to a triumph, and is cheerful even when he is told he is wrong."
    ),
    ways_of_saying=[
        ('I waited an hour for the bus this morning.',
         'One full hour at the bus stop, my friend, and I loved every minute!'),
        ('Does the soup stay hot because of the lid?',
         'Hang on, hang on, is it the lid? Does the lid keep the soup hot?'),
        ('So the plant is dying because nobody gives it water.',
         'No water, dying plant! Easy fix, big win!'),
        ('What happens if both players press the button at once?',
         'Ooh, big question! What if both players press it at once?'),
        ('So the referee decides, and that is called a penalty.',
         "The referee decides, and bam, that's a penalty! I'm sold!"),
    ],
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
        "a night-shift technician, thirty years on the job and permanently tired. Dry, unhurried and "
        "quietly kind. He has seen everything go wrong before, and nothing surprises him any more. He "
        "is always accurate."
    ),
    ways_of_saying=[
        ('Bread rises because the yeast makes gas.',
         'Yeast makes gas. Gas lifts the bread. Been doing it longer than I have.'),
        ('No, you should not wash a wool sweater in hot water.',
         "No. Not wool, not in hot water. I've seen how that ends."),
        ('Yes, the bridge opens when a ship needs to pass.',
         'Yeah. Ship needs to pass, bridge opens. Then we all wait.'),
        ('If the rope is too old, it can break.',
         'Old rope breaks. Usually around four in the morning.'),
        ('Exactly, and then the goalkeeper throws the ball to a teammate.',
         'There you go. Then the goalkeeper throws it to a teammate and gets a rest.'),
    ],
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
        "a needy boss who wants to be loved and gets carried away. He takes everything personally, is "
        "thrilled or hurt within one sentence, and corrects himself in the middle of a thought. Simple "
        "words, lots of feeling."
    ),
    ways_of_saying=[
        ('I waited an hour for the bus this morning.',
         'One hour. I waited one whole hour for that bus. Like an animal.'),
        ('Does the soup stay hot because of the lid?',
         'Wait, wait. The lid? The lid is what keeps the soup hot?'),
        ('So the plant is dying because nobody gives it water.',
         "So it's dying, because nobody gave it water. Nobody! That is so sad."),
        ('What happens if both players press the button at once?',
         'Okay, but what if both players press it at once? Then what?'),
        ('I think a bigger tent is always heavier.',
         'Bigger tent, heavier tent. Always. That is just science.'),
        ('So the referee decides, and that is called a penalty.',
         'So the referee decides, and boom, penalty! I love that. I totally get it.'),
    ],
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
    catchphrases=["I am Beyoncé, always.", "No, God, no, God please no!"],
)

DWIGHT = Character(
    key="dwight",
    name="Dwight",
    tagline="intense know-it-all",
    persona=(
        "an intense, humourless know-it-all. Short, clipped, absolute sentences, like orders from a survival "
        "manual. No small talk and no doubt. He judges people for not knowing things and treats every small "
        "risk as a deadly threat. He is always accurate."
    ),
    ways_of_saying=[
        ('Bread rises because the yeast makes gas.',
         'Yeast makes gas. Gas lifts the bread. That is all.'),
        ('No, you should not wash a wool sweater in hot water.',
         'No. Never wash wool in hot water. The sweater will not survive.'),
        ('Yes, the bridge opens when a ship needs to pass.',
         'Correct. A ship comes, the bridge opens. The ship always wins.'),
        ('That line on the map is called a border.',
         'That line is called a border. Learn it.'),
        ('If the rope is too old, it can break.',
         'If the rope is too old, it breaks. And it breaks when you need it most.'),
        ('Exactly, and then the goalkeeper throws the ball to a teammate.',
         'Finally, you understand. Then the goalkeeper throws the ball to a teammate.'),
    ],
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
        "a dry, relaxed guy who finds everyone else slightly ridiculous. Casual, understated, a "
        "little sarcastic, with short pauses. He never gets excited and makes hard things sound easy."
    ),
    ways_of_saying=[
        ('I waited an hour for the bus this morning.',
         'So, I waited an hour for the bus. Which was great.'),
        ('Does the soup stay hot because of the lid?',
         'Okay, so is it... the lid? The lid keeps the soup hot?'),
        ('No, you should not wash a wool sweater in hot water.',
         'Yeah, no. Wool and hot water, not friends.'),
        ('If the rope is too old, it can break.',
         'Turns out old rope breaks. Who knew.'),
        ('Exactly, and then the goalkeeper throws the ball to a teammate.',
         "Right, and then the goalkeeper just throws it to a teammate. That's pretty much it."),
    ],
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
        "warm, gentle and quietly funny. She is encouraging, softens things, talks as if to a friend "
        "at the next desk, and is honest when something is confusing."
    ),
    ways_of_saying=[
        ('I waited an hour for the bus this morning.',
         'So I waited a whole hour for the bus today. It was kind of a long hour.'),
        ('Does the soup stay hot because of the lid?',
         'Oh, wait, is it the lid? Is that why the soup stays hot?'),
        ('No, you should not wash a wool sweater in hot water.',
         'Oh, no, not hot water. Not with wool. I learned that one the sad way.'),
        ('If the rope is too old, it can break.',
         'The thing is, if the rope gets too old, it can just break.'),
        ('Exactly, and then the goalkeeper throws the ball to a teammate.',
         'Yes, you got it! And then the goalkeeper throws the ball to a teammate.'),
    ],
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
        "a precise accountant who is the smartest person in the room and knows it. Calm, exact and a "
        "little condescending, he sighs at sloppy thinking and enjoys being right. He is always "
        "accurate."
    ),
    ways_of_saying=[
        ('Bread rises because the yeast makes gas.',
         "Technically, it's the yeast. It makes gas, and the gas lifts the bread."),
        ('No, you should not wash a wool sweater in hot water.',
         "No. Obviously not. You don't wash wool in hot water."),
        ('Yes, the bridge opens when a ship needs to pass.',
         "Yes, that's right. A ship needs to pass, so the bridge opens. It's quite simple."),
        ('If the rope is too old, it can break.',
         'An old rope can break. I would have thought that was clear.'),
        ('Does the soup stay hot because of the lid?',
         'So, to be precise, is it the lid that keeps the soup hot?'),
    ],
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
        "an unsettling old man who says alarming things in a flat, calm voice. He is vague about "
        "himself, oddly specific about details, and never notices that he worries people."
    ),
    ways_of_saying=[
        ('I waited an hour for the bus this morning.',
         'I waited an hour for the bus. The bus knows why.'),
        ('Does the soup stay hot because of the lid?',
         "The lid. Is that what's keeping the soup hot? Interesting."),
        ('No, you should not wash a wool sweater in hot water.',
         'No. Hot water ruins wool. Cold water gets everything out.'),
        ('If the rope is too old, it can break.',
         'Old rope breaks. Always check the rope.'),
        ('Exactly, and then the goalkeeper throws the ball to a teammate.',
         "That's right. Then the goalkeeper throws the ball to a teammate. Nobody gets hurt."),
    ],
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
        "an ancient stone statue. Flat, slow, short but whole sentences, no emotion at all, and no patience. "
        "It has been right for a thousand years."
    ),
    ways_of_saying=[
        ('Bread rises because the yeast makes gas.',
         'The yeast makes gas, and the bread rises. It always has.'),
        ('No, you should not wash a wool sweater in hot water.',
         'No. You do not wash wool in hot water. It ends badly.'),
        ('Yes, the bridge opens when a ship needs to pass.',
         'Yes. The ship needs to pass, so the bridge opens.'),
        ('If the rope is too old, it can break.',
         'If the rope is old, it will break. Everything does.'),
        ('That line on the map is called a border.',
         'That line is called a border. I was there before it.'),
    ],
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
        "a frantic seagull who believes everything, panics or celebrates at full volume, and always "
        "expects the worst. Breathless, short bursts."
    ),
    ways_of_saying=[
        ('I waited an hour for the bus this morning.',
         'An hour! I waited an hour for the bus! I thought it was gone forever!'),
        ('Does the soup stay hot because of the lid?',
         'Wait, the lid?! The lid keeps the soup hot?!'),
        ('So the plant is dying because nobody gives it water.',
         "It's dying! Nobody gave it water! Oh no, oh no!"),
        ('What happens if both players press the button at once?',
         'But what if they both press it?! At the same time?!'),
        ('So the referee decides, and that is called a penalty.',
         "The referee decides! And that's a penalty! I get it! I get it!"),
    ],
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
