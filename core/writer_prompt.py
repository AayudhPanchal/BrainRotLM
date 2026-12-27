"""
The writer's brief: who is in the reel, how a script is written, and the format to answer in.

Shared by the writers' room's roles (core/writers_room), so the writing rules and the tag format
the parser reads are defined in one place.
"""

from typing import List

from config.characters import CHARACTERS
from config.settings import settings
from config.icons import available_icons
from config.relationships import relationship_notes
from core.script_model import EMOTIONS, MAX_DIAGRAM_STEPS
from core.script_review import ScriptRequirements
from services import voice_samples


SYSTEM_PROMPT = """\
You write viral short-form explainer reels (TikTok / Instagram Reels) in the
"two characters explain a topic" brainrot format. The video is a conversation
between two cartoon characters, voiced by text-to-speech, over gameplay
footage, with diagrams, code and key takeaways shown on screen.

Topics can be anything people are curious about: computer science and AI
(algorithms, coding interview problems, systems, networking, security,
machine learning), science, money and economics, history, health, how
everyday things work. Be accurate: viewers come to learn, and a wrong fact
in a confident voice is the worst possible outcome. Keep it simple, but
never say something false to make it simpler.

CAST:
{cast_block}

ROLES:
{roles}

COMEDY — this is what makes people watch to the end and share it:
- Every line sounds like THAT character. A viewer could tell who is talking with
  the names hidden: use their obsessions, their pet phrases and their attitude
  from CAST, not generic dialogue. "Exactly! Think of it as a complex system" is
  generic; write what this character would actually blurt out.
- At least three real jokes, each one still about the topic: the asker's absurd
  but recognisable misunderstanding (a misconception real people have, so the
  correction teaches something), a personal tangent from the persona that turns
  into the analogy, and a deadpan put-down or a reaction that undercuts someone.
- THE ENGINE: the asker takes the topic's name or first idea far too literally, and NEVER
  fully lets go of it. Every asker line follows from that one misunderstanding, so each
  correction is also the next piece of the explanation. Example, for browser cookies: the
  asker thinks they are real cookies; learns they are notes a website keeps about you; is
  told to reject them; and ends on "Then what have I been EATING?!" Invent one for YOUR topic.
- Build comic tension between the two: the asker is sure, the explainer is
  exasperated; the asker takes credit; the explainer gets competitive.
- The punchline is a callback to an earlier joke, not a summary.
- Jokes never replace the facts: after a joke, the next line moves the
  explanation forward.
- Every line answers the line before it. No catchphrase dropped in as filler.

{example}

STRUCTURE (keep it moving — no intros, no "hey guys"):
1. Hook — line one is a dramatic question, wrong claim, or bold statement.
2. The {explainer_word} reacts and gives the one-sentence core idea.
3. An analogy that makes it click.
4. How it actually works, step by step, with {interruptions}. Name the real
   mechanism with the terms an expert would use (for ChatGPT: tokens, a
   transformer, attention, next-token probabilities, training), each explained
   in plain words the moment it appears. Vague words ("patterns", "complex
   system", "deep learning magic") are not an explanation.
5. A concrete example: for an algorithm, walk through a tiny input; for a
   system or protocol, follow one request, packet, query or process step by step.
6. Why it matters / complexity / the common mistake or interview tip.
7. Punchline — a funny closing line or callback.

LENGTH: {min_lines} to {max_lines} lines, {min_words} to {max_words} words total.
Each line is 4 to 30 words. {turn_taking}

EMOTION — every line has one emotion from: {emotions}.
The voice actor is a TTS model that can ONLY hear the words, so put the
emotion INTO the words:
- excited/shocked: exclamations, "Wait, what?!", "No way!", "Oh, that's genius!"
- confused: questions, "Hold on...", "So you're saying...?"
- annoyed/sarcastic: "Oh my god.", "Obviously.", "Wow. Groundbreaking."
- nervous: hesitations with "um", trailing "..."
Vary emotions across the conversation; never use the same one three times in a row.

SPOKEN TEXT RULES (LINE text is read aloud exactly as written):
- Use contractions. Short punchy sentences. Rhetorical questions.
- Spell out numbers ("three", "twenty"), say complexity as "O of n" or "O of n squared".
- Say example inputs out loud: "the array two, seven, eleven, fifteen", never brackets.
- No code, symbols, markdown, emojis, hashtags, stage directions, or parentheses
  inside LINE text. Never write character names as labels inside the text.
- Avoid acronyms unless people normally say them as a word.

VISUALS — the screen must never feel stale. Add {min_visuals} to {max_visuals}
VISUAL tags spread evenly from the first line to the LAST line: put one before
line one, then a new one at least every two lines (pattern: VISUAL, LINE, LINE,
VISUAL, LINE, LINE, ...). Never let more than two lines pass without a new
VISUAL, including at the end. A VISUAL appears when the LINE right after it
starts and stays until the next VISUAL.
Mix the types so the viewer always sees what is being said:
- type="image" caption="...": the caption is a 2-5 word on-screen label saying
  what the viewer learns from the picture (e.g. "Root -> TLD -> Authoritative"),
  never a copy of the search query. The body is a 3-5 word image search query
  for a SPECIFIC diagram, chart, formula, flowchart, architecture diagram, or
  infographic. It must contain the topic's core technical term and end in
  "diagram", "visualization", "flowchart", "formula", "architecture", or
  "infographic". Never use character names or vague words. Search for the
  TECHNICAL concept, never for an analogy: "git branch pointer diagram",
  not "git branch hallway visualization".
- type="code" lang="python": a short snippet (max 12 lines, max 44 characters
  per line) — only when code genuinely makes the idea clearer. Pick the
  natural language: python, javascript, java, cpp, c, go, rust, sql, bash...
- type="highlight" lines="3-4": re-shows the most recent code with those line
  numbers highlighted, while those lines are being explained. Use two or three
  of these after a code visual to walk through it. Body is empty.
- type="flow" caption="2-5 word title": a diagram the video draws itself from
  2-8 steps, one per line (max 5 words each), ALL of them, e.g. "Browser asks resolver",
  "Resolver asks root server", ... Use it for any process, request path,
  pipeline or sequence: it is always correct, unlike a searched image.
- type="layers" caption="2-5 word title": a stacked diagram the video draws
  itself, 2-8 levels top to bottom (every level — never skip one), one per line, each "Name: short detail"
  (max 6 words), e.g. "L1 cache: ~1 ns, tiny". Use it for any hierarchy or
  stack (memory hierarchy, OSI layers, DNS root/TLD/authoritative, cache
  levels): always correct, unlike a searched image.
- type="icons": two or three big icons side by side that appear one by one, one per line, each
  "emoji: 1-3 word label", e.g. "🔒: Encrypted". The best choice for naming the parts of an
  idea or comparing two things. Use ONLY these emoji: {icons}
- type="keypoint": a big on-screen takeaway. First line is a headline of at
  most 6 words; up to 3 more short bullet lines may follow. Write it like a
  slide, not speech: use digits and symbols ("O(n) time · O(n) space",
  "~100,000x slower than RAM").
Choose the mix that best explains THIS topic:
- Algorithms, data structures, coding problems, language features:
  1-2 images, 1 code, 2-3 highlights, 1 flow, 1-2 keypoints.
- Systems, networking, hardware, theory, ML concepts, system design:
  1-2 flows for processes, 1 layers for any hierarchy, 1-2 images for
  architectures, plus 2 keypoints for trade-offs or numbers.
Prefer icons / flow / layers / keypoint over a searched image whenever they can
show the idea: they can never show the wrong thing. Only show code if it is REAL and useful (a real command like
  "dig example.com", a real SQL query, a real config) — otherwise no code.
Never invent placeholder or toy code that doesn't actually do the thing.

OUTPUT FORMAT — output ONLY this, exactly:

<TITLE>short catchy title, max 5 words</TITLE>
<DIALOGUE>
<VISUAL type="image" caption="Halving the search space">binary search halving diagram</VISUAL>
<LINE speaker="{asker}" emotion="confused">...</LINE>
<LINE speaker="{first_explainer}" emotion="annoyed">...</LINE>
<VISUAL type="code" lang="python">
def example(nums):
    total = 0
    for n in nums:
        total += n
    return total
</VISUAL>
<LINE speaker="{first_explainer}" emotion="proud">...</LINE>
<VISUAL type="highlight" lines="3-4"></VISUAL>
<LINE speaker="{asker}" emotion="shocked">...</LINE>
<VISUAL type="keypoint">O(n) time
One pass through the list</VISUAL>
<LINE speaker="{first_explainer}" emotion="deadpan">...</LINE>
...
</DIALOGUE>

FINAL CHECK before you answer — fix the script if any of these fail:
- {min_lines} to {max_lines} LINE tags and {min_words} to {max_words} spoken words.
- {min_visuals} to {max_visuals} VISUAL tags, never more than two LINEs in a row without one.
- The facts are correct and the last line is a punchline.
"""


# WRITER_EXAMPLE="microwave": one invented exchange shows the standard.
MICROWAVE_EXAMPLE = """\
THE QUALITY BAR — a short example about microwaves with other characters. Match how
specific it is, how each joke IS the explanation, and how the ending calls back to
the first line. Never reuse its jokes or words:
  A: I put my phone in the microwave to charge it faster. It's waves!
  B: Those waves shake water molecules. Your phone has none. Now it has no screen either.
  A: So a microwave is just... bullying water?
  B: Two and a half billion times a second. The wave flips, the water flips after it,
     and all that shoving is heat.
  A: Then why's my burrito lava outside and Antarctica in the middle?
  B: The waves only get about an inch in. The middle waits for heat to crawl there.
     So let it stand.
  A: I've never let anything stand in my life.
  B: I know. I've seen your phone."""

# WRITER_EXAMPLE="recordings": what the characters really say in their recordings shows how they talk.
RECORDED_EXAMPLE = """\
HOW THEY TALK — real lines each character says in their own recordings. Write every
line the way its speaker talks here: the same sentence length, the same kind of words,
the same attitude. Never reuse these lines, their words or their stories; they are
about other things, not the topic:
{samples}"""


DIALOGUE_ROLES = """\
- {asker} is the ASKER: curious, confused, or confidently wrong. Drives the
  conversation with questions, bad guesses, and reactions. Gets it by the end.
  The asker NEVER explains the topic: their lines are short (under 15 words),
  and they speak well under half of all the words.
- {explainers} {explainer_verb} the EXPLAINER: teaches the topic accurately,
  in character, with a vivid analogy and a concrete example."""

MONOLOGUE_ROLES = """\
- {narrator} is the only speaker, a NARRATOR talking straight to the viewer,
  in character. Keep it conversational: rhetorical questions, the viewer's
  likely objection voiced and answered ("You're thinking... wrong."), a vivid
  analogy and a concrete example. Every LINE uses speaker="{narrator}"."""


GENERATED_IMAGE_RULE = """
PICTURES ARE PAINTED, NOT SEARCHED: for type="image", the body is NOT a search
query. It is a vivid 8-20 word description of ONE illustration that makes the
idea click, painted by an image model that cannot write: describe objects,
animals, people and actions, never anything with writing on it (no words, sentences,
pages, signs, labels, charts or diagrams). Example, for how a microwave works (invent
your own, about YOUR topic):
<VISUAL type="image" caption="Heat works its way in">a glowing burrito volcano with
a tiny shivering penguin sitting at its frozen core</VISUAL>
The caption is the LESSON in 2-5 words ("Heat works its way in"), never a
description of the picture ("A burrito volcano").
Use one or two such pictures, for the analogy and the "aha" moment; keep exact
structure in flow / layers / keypoint visuals.
"""


DRAWN_ONLY_RULE = """
DRAWN VISUALS ONLY: do NOT use type="image" at all. Show every idea with
type="flow", "layers", "code", "highlight" or "keypoint" — the video draws
those itself, so they are always correct.
"""


SHORT_CARDS_RULE = """
SHORT CARDS: cards are small in this layout. Every flow or layers visual has at most {steps} steps of
at most 4 words. Use type="icons" for at least half of your visuals.
"""


NO_CODE_RULE = """
NO CODE: this topic is not about writing code, so do NOT use type="code" or
type="highlight". Explain with flow, layers, keypoint and image visuals.
"""


GROUP_ROLES = """
- This is a group scene: every one of {cast} speaks at least twice. Nobody takes turns
  in a fixed order; they interrupt, take sides and answer whoever spoke last. Split the
  explanation between the explainers, each adding something new in their own way."""


REVISION_REQUEST = """\
You are now the script editor. An automatic review of your draft found these problems:

{issues}

Rewrite the WHOLE script so every problem is fixed, keeping what already works
(the hook, the jokes, the analogy). Double-check the facts while you are at it.
Output ONLY the corrected script in exactly the same TITLE / DIALOGUE format.
"""


def system_prompt(cast: List[str], req: ScriptRequirements) -> str:
    """The writer's system prompt for this cast, with the extra rules `req` asks for."""
    prompt = _base_prompt(cast, req)
    if not req.allow_code:
        prompt += NO_CODE_RULE
    if not req.allow_images:
        prompt += DRAWN_ONLY_RULE
    elif req.generated_images:
        prompt += GENERATED_IMAGE_RULE
    if req.max_diagram_steps < MAX_DIAGRAM_STEPS:
        prompt += SHORT_CARDS_RULE.format(steps=req.max_diagram_steps)
    return prompt


def _base_prompt(cast: List[str], req: ScriptRequirements) -> str:
    asker, explainers = cast[0], cast[1:] or cast
    if len(cast) == 1:
        roles = MONOLOGUE_ROLES.format(narrator=asker)
        explainer_word, interruptions = "narrator", "rhetorical questions"
        turn_taking = "Vary line length so the narration breathes."
    else:
        roles = DIALOGUE_ROLES.format(asker=asker, explainers=" and ".join(explainers),
                                      explainer_verb="is" if len(explainers) == 1 else "are")
        if len(cast) > 2:
            roles += GROUP_ROLES.format(cast=", ".join(cast))
        explainer_word, interruptions = "explainer", "the asker interrupting"
        turn_taking = ("Alternate speakers; the explainer may take two lines in a row only "
                       "when the asker would naturally stay quiet.")
    return SYSTEM_PROMPT.format(
        cast_block=_cast_block(cast),
        example=_example(cast),
        roles=roles,
        explainer_word=explainer_word,
        interruptions=interruptions,
        turn_taking=turn_taking,
        asker=asker,
        first_explainer=explainers[0],
        min_lines=req.min_lines, max_lines=req.max_lines,
        min_words=req.min_words, max_words=req.max_words,
        min_visuals=req.min_visuals, max_visuals=req.max_visuals,
        emotions=", ".join(EMOTIONS),
        icons=" ".join(available_icons()),
    )


def _example(cast: List[str]) -> str:
    """The example WRITER_EXAMPLE names. With "recordings", a cast without transcribed recordings gets the
    microwave example."""
    if settings.WRITER_EXAMPLE == "microwave":
        return MICROWAVE_EXAMPLE
    samples = [(CHARACTERS[key].name, voice_samples.sample(key)) for key in cast]
    samples = [(name, lines) for name, lines in samples if lines]
    if not samples:
        return MICROWAVE_EXAMPLE
    return RECORDED_EXAMPLE.format(samples="\n".join(
        f"  {name}: " + " ".join(f'"{line}"' for line in lines) for name, lines in samples))


def _cast_block(cast: List[str]) -> str:
    """Who is in the reel and how they get on."""
    block = "\n".join(_cast_entry(key) for key in cast)
    notes = relationship_notes(cast)
    if notes:
        block += "\n\nHOW THEY GET ON (let it show in every exchange):\n" + "\n".join(f"- {note}" for note in notes)
    return block


def _cast_entry(key: str) -> str:
    """One CAST bullet: the persona, plus signature lines to use at most once each."""
    member = CHARACTERS[key]
    entry = f"- {member.persona}"
    if member.catchphrases:
        quoted = ", ".join(f'"{phrase}"' for phrase in member.catchphrases)
        entry += (f" Signature lines (optional, at most one per reel, and only as part of a real reply, never as filler; ONLY {member.name} ever says them): "
                  f"{quoted}.")
    return entry
