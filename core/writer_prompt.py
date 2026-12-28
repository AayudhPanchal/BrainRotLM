"""
The writer's brief: who is in the reel, how a script is written, and the format to answer in.

Shared by the writers' room's roles (core/writers_room), so the writing rules and the tag format
the parser reads are defined in one place. Each character's voice comes from what they really say in
their own recording (services/voice_samples.py), not from rules about jokes (D54, D58).
"""

from typing import List

from config.characters import CHARACTERS
from config.icons import available_icons
from config.relationships import relationship_notes
from core.script_model import EMOTIONS, MAX_DIAGRAM_STEPS
from core.script_review import ScriptRequirements
from services import voice_samples


SYSTEM_PROMPT = """\
You write a short explainer reel: two characters talk about one topic while gameplay plays
behind them and simple diagrams and pictures appear on screen. The viewers are ordinary people
scrolling on their phones. They should learn something real, follow all of it on the first watch,
and want to keep watching.

THE CAST — every line must sound like the person saying it, the way they really talk:
{cast_block}

ROLES:
{roles}

WHAT MAKES IT GOOD:
- Plain words and short sentences people say out loud. One idea per line. When a term is needed,
  say what it means in the same line.
- Correct: use only the facts in the plan, and never invent a number.
- Not boring: open on a question or a surprising claim; use one everyday comparison that makes it
  click; follow one concrete example step by step; end on a line that pays off the opening.
- Each line answers or reacts to the line just before it.
- The personality is in HOW they say things, not in extra lines: no catchphrase as filler, no
  stories that do not help explain, and each signature line at most once.

LENGTH: {min_lines} to {max_lines} lines, {min_words} to {max_words} words in all. Each line is 4 to
25 words. {turn_taking}

SPOKEN TEXT (a voice model reads every LINE aloud exactly as written):
- Contractions. Numbers as words ("three", "twenty"). Every word spelled the normal way, never
  sounded out with hyphens. No symbols, code, markdown, emojis, brackets, stage directions or name
  labels inside a line.
- Put the feeling into the words ("Wait, what?!", "Hold on...", "Obviously."). Every line has one
  emotion from: {emotions}. Vary them.

VISUALS: {min_visuals} to {max_visuals} VISUAL tags: one before the first line, then a new one at
least every two lines, until the end. Each shows what is being said at that moment:
- type="flow" caption="2-5 word title": 2 to {max_steps} steps, one per line, at most 5 words each. For
  any process or sequence.
- type="layers" caption="2-5 word title": 2 to {max_steps} levels from top to bottom, one per line,
  each "Name: short detail". For any hierarchy.
- type="icons": two or three, one per line, each "emoji: 1-3 word label". Use only these emoji:
  {icons}
- type="keypoint": a headline of at most 6 words, then up to 3 short lines. Digits and symbols are
  fine here ("O(n) time", "~50 ms").
{code_rule}
{image_rule}

OUTPUT — only this:
<TITLE>catchy title, at most 5 words</TITLE>
<DIALOGUE>
<VISUAL type="icons">❓: The question
✅: The answer</VISUAL>
<LINE speaker="{asker}" emotion="confused">...</LINE>
<LINE speaker="{first_explainer}" emotion="neutral">...</LINE>
<VISUAL type="flow" caption="How it works">First step
Second step
Third step</VISUAL>
<LINE speaker="{asker}" emotion="excited">...</LINE>
...
</DIALOGUE>
"""


DIALOGUE_ROLES = """\
- {asker} ASKS what a curious viewer would ask next, sometimes with a wrong guess that gets
  corrected. Short lines; well under half of all the words. Never explains.
- {explainers} {explainer_verb} the topic: accurately, simply, in their own way of talking."""

MONOLOGUE_ROLES = """\
- {narrator} is the only speaker, talking straight to the viewer in their own way of talking:
  asks the viewer's questions aloud and answers them. Every LINE uses speaker="{narrator}"."""

GROUP_ROLES = """
- Everyone in {cast} speaks at least twice; they answer whoever spoke last, and each explainer
  adds something new."""


CODE_RULE = """\
- type="code" lang="python": only real, working code the topic is about (at most 12 lines of 44
  characters). Then type="highlight" lines="2-3" with an empty body points at lines of it."""

NO_CODE_RULE = """\
- No code: this topic is not about writing code, so never use type="code" or type="highlight"."""

PAINTED_IMAGE_RULE = """\
- type="image" caption="the lesson in 2-5 words": a painted picture of the everyday comparison.
  The body paints the comparison THIS script uses, as ONE real scene in 8 to 20 words: the actual
  everyday objects, animals or people in that comparison, doing what the line says, the way a children's
  book would draw it. No names (the painter cannot draw the cast), no abstract shapes, lines or waves,
  and nothing with writing on it (no words, signs, labels, charts or diagrams). One or two per reel."""

SEARCHED_IMAGE_RULE = """\
- type="image" caption="the lesson in 2-5 words": a picture found by web search. The body is a 3 to 5
  word search query for a diagram of the technical idea, ending in "diagram". One or two per reel."""

NO_IMAGE_RULE = """\
- No pictures: never use type="image"; the video draws every other type itself."""


REVISION_REQUEST = """\
An automatic review of your script found these problems:

{issues}

Rewrite the WHOLE script so every problem is fixed, keeping what already works (the opening, the
comparison, the example). Output ONLY the corrected script in the same TITLE / DIALOGUE format.
"""


def system_prompt(cast: List[str], req: ScriptRequirements) -> str:
    """The writer's system prompt for this cast and these requirements."""
    asker, explainers = cast[0], cast[1:] or cast
    if len(cast) == 1:
        roles = MONOLOGUE_ROLES.format(narrator=asker)
        turn_taking = "Vary the line length so it breathes."
    else:
        roles = DIALOGUE_ROLES.format(asker=asker, explainers=" and ".join(explainers),
                                      explainer_verb="explains" if len(explainers) == 1 else "explain")
        if len(cast) > 2:
            roles += GROUP_ROLES.format(cast=", ".join(cast))
        turn_taking = "Alternate speakers, except when the asker would naturally stay quiet."
    return SYSTEM_PROMPT.format(
        cast_block=_cast_block(cast),
        roles=roles,
        turn_taking=turn_taking,
        asker=asker,
        first_explainer=explainers[0],
        min_lines=req.min_lines, max_lines=req.max_lines,
        min_words=req.min_words, max_words=req.max_words,
        min_visuals=req.min_visuals, max_visuals=req.max_visuals,
        max_steps=min(req.max_diagram_steps, MAX_DIAGRAM_STEPS),
        emotions=", ".join(EMOTIONS),
        icons=" ".join(available_icons()),
        code_rule=CODE_RULE if req.allow_code else NO_CODE_RULE,
        image_rule=_image_rule(req),
    )


def _image_rule(req: ScriptRequirements) -> str:
    if not req.allow_images:
        return NO_IMAGE_RULE
    return PAINTED_IMAGE_RULE if req.generated_images else SEARCHED_IMAGE_RULE


def _cast_block(cast: List[str]) -> str:
    """Who is in the reel, how each one talks, and how they get on."""
    block = "\n".join(_cast_entry(key) for key in cast)
    notes = relationship_notes(cast)
    if notes:
        block += "\n\nHOW THEY GET ON:\n" + "\n".join(f"- {note}" for note in notes)
    return block


def _cast_entry(key: str) -> str:
    """One character: the persona, real lines from their recording, and signature lines."""
    member = CHARACTERS[key]
    entry = f"- {member.persona}"
    lines = voice_samples.sample(key)
    if lines:
        quoted = " ".join(f'"{line}"' for line in lines)
        entry += (f"\n  How {member.name} really talks (lines from their own recording, about other things; copy "
                  f"the rhythm, words and attitude, never the lines or their stories): {quoted}")
    if member.catchphrases:
        quoted = ", ".join(f'"{phrase}"' for phrase in member.catchphrases)
        entry += f"\n  Signature lines, each at most once, only from {member.name}: {quoted}."
    return entry
