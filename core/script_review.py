"""
Deterministic quality checks for a generated DialogueScript.

`find_issues` returns human-readable problems that are fed back to the LLM
as an editor's notes, so a draft can be revised against concrete faults
instead of hoping the next random draft is better.
"""

import ast
import re
from dataclasses import dataclass
from typing import List

from config.characters import CHARACTERS
from core.script_model import MAX_DIAGRAM_STEPS, DialogueScript, parse_line_numbers

# Languages whose syntax we can verify locally.
_SYNTAX_CHECKERS = {
    "python": lambda code: ast.parse(code),
}

MAX_LINES_PER_VISUAL = 3
MIN_LINES_FOR_VARIETY = 4      # a speaker with this many lines should vary their delivery
MAX_SHARE_OF_ONE_EMOTION = 0.5
MAX_WORDS_PER_VISUAL = 30     # ~11 s at a natural ~2.8 words/s (34 still let a 13 s card through)
MAX_SAME_EMOTION_RUN = 2
MAX_ASKER_SHARE = 0.48        # the asker reacts and questions; explainers carry the content
MIN_LINES_IN_A_GROUP = 2      # with three or more characters, each says at least this much
THIN_EXPLANATION_WORDS = 9
MAX_SHARE_OF_THIN_EXPLANATIONS = 0.5
MAX_ASKER_STATEMENTS = 1      # long non-question asker lines allowed (e.g. the final recap)
ASKER_STATEMENT_WORDS = 12
REPEAT_OVERLAP = 0.7           # share of words two lines have in common to count as a repeat
MIN_WORDS_TO_COMPARE = 4       # "Wait, what?!" twice is a reaction, not a repeat
MIN_CATCHPHRASE_WORDS = 3      # shorter signature lines ("False.") are ordinary words in anyone's mouth
CAPTION_DESCRIPTION_OVERLAP = 0.6   # an image caption sharing this much with its picture describes it


@dataclass
class ScriptRequirements:
    min_lines: int = 12
    max_lines: int = 18
    min_words: int = 140
    max_words: int = 230
    min_visuals: int = 7
    max_visuals: int = 11
    allow_images: bool = True     # False = drawn visuals only (flow/layers/code/keypoint)
    allow_code: bool = True       # False = the topic has no real code worth showing
    max_diagram_steps: int = MAX_DIAGRAM_STEPS   # fewer when the layout keeps cards short
    generated_images: bool = False  # True = image bodies describe an illustration, not a search query


def find_issues(script: DialogueScript, req: ScriptRequirements) -> List[str]:
    issues: List[str] = []
    issues += _length_issues(script, req)
    issues += _visual_issues(script, req)
    issues += _code_issues(script)
    issues += _delivery_issues(script)
    issues += _repetition_issues(script)
    issues += _role_issues(script)
    issues += _quiet_cast(script)
    issues += borrowed_catchphrases(script)
    issues += _copied_recordings(script)
    issues += _filler_catchphrases(script)
    issues += _repeated_catchphrases(script)
    issues += _worn_out_jokes(script)
    issues += _vague_explanations(script)
    if req.generated_images:
        issues += _unpaintable_pictures(script)
    return issues


MAX_BARE_CATCHPHRASES = 1


def _repeated_catchphrases(script: DialogueScript) -> List[str]:
    """A signature line said more than once ("False." in every answer) stops sounding like the character."""
    out = []
    for key in script.cast:
        if key not in CHARACTERS:
            continue
        spoken = [_words(line.text) for line in script.lines if line.speaker == key]
        for phrase in CHARACTERS[key].catchphrases:
            times = sum(_contains(words, _words(phrase)) for words in spoken)
            if times > 1:
                out.append(f'{CHARACTERS[key].name} says "{phrase}" in {times} lines; keep it to one line at most.')
    return out


def _filler_catchphrases(script: DialogueScript) -> List[str]:
    """Lines that are nothing but a catchphrase: one can be a punchline, more are filler."""
    bare = [i + 1 for i, line in enumerate(script.lines)
            if line.speaker in CHARACTERS
            and _words(line.text) in [_words(phrase) for phrase in CHARACTERS[line.speaker].catchphrases]]
    if len(bare) <= MAX_BARE_CATCHPHRASES:
        return []
    return [f"Lines {bare} are only a catchphrase, which is filler; replace each with a joke or reaction "
            f"that answers the line before it."]


WORN_OUT_JOKES = ("that's what she said",)     # in 7 of ablation A1's 24 scripts; the owner rated all 7 a 1


def _worn_out_jokes(script: DialogueScript) -> List[str]:
    """Stock jokes nobody in the cast may use, whoever's they were."""
    return [f'Line {i + 1} uses the stock joke "{joke}"; replace it with a joke about this topic.'
            for i, line in enumerate(script.lines) for joke in WORN_OUT_JOKES
            if _contains(_words(line.text), _words(joke))]


VAGUE_PHRASES = ("complex system", "learns patterns", "learn patterns", "pattern machine", "works its magic",
                 "super smart", "does its thing")


def _vague_explanations(script: DialogueScript) -> List[str]:
    """Explainer lines that sound like an explanation but name no mechanism."""
    explainers = script.cast[1:] or script.cast
    out = []
    for i, line in enumerate(script.lines):
        vague = [phrase for phrase in VAGUE_PHRASES if phrase in line.text.lower()]
        if vague and line.speaker in explainers:
            out.append(f'Line {i + 1} says "{vague[0]}", which explains nothing; say what actually happens, '
                       f"step by step, in plain words.")
    return out


WRITTEN_THINGS = frozenset("word words sentence sentences text letter letters label labels sign signs page "
                           "pages paragraph chart diagram graph document documents equation code".split())


def _unpaintable_pictures(script: DialogueScript) -> List[str]:
    """Painted pictures with writing in them come out as gibberish."""
    out = []
    for v in script.visuals:
        written = sorted(WRITTEN_THINGS & set(_words(v.content))) if v.kind == "image" else []
        if written:
            out.append(f'Picture "{v.content}" contains writing ({", ".join(written)}), which the image model '
                       f"cannot draw; describe objects, animals or people doing something instead.")
    return out


def _copied_recordings(script: DialogueScript) -> List[str]:
    """Lines that repeat what the speaker says in its own recording, instead of only talking like it."""
    from services.voice_samples import COPIED_WORDS, copied_from_recording

    return [f"Line {i + 1} copies {COPIED_WORDS}+ words in a row from what {line.speaker} says in their recording; "
            f"talk like them about the topic, in new words." for i, line in enumerate(script.lines)
            if copied_from_recording(line.text, line.speaker)]


def borrowed_catchphrases(script: DialogueScript) -> List[str]:
    """Lines where a character says another character's signature line."""
    out = []
    for i, line in enumerate(script.lines):
        spoken = _words(line.text)
        speaker = CHARACTERS[line.speaker].name if line.speaker in CHARACTERS else line.speaker
        for owner in CHARACTERS.values():
            if owner.key == line.speaker:
                continue
            for phrase in owner.catchphrases:
                phrase_words = _words(phrase)
                if len(phrase_words) >= MIN_CATCHPHRASE_WORDS and _contains(spoken, phrase_words):
                    out.append(f'Line {i + 1}: {speaker} says {owner.name}\'s catchphrase "{phrase}"; '
                               f"only {owner.name} says it. Rewrite the line in {speaker}'s own voice.")
    return out


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def _contains(words: List[str], phrase: List[str]) -> bool:
    return any(words[i:i + len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1))


def _repetition_issues(script: DialogueScript) -> List[str]:
    """A line that mostly repeats an earlier one adds length but nothing to learn."""
    seen = []
    repeats = []
    for n, line in enumerate(script.lines, 1):
        words = set(re.findall(r"[a-z']+", line.text.lower()))
        if len(words) >= MIN_WORDS_TO_COMPARE and any(
                len(words & earlier) / len(words | earlier) >= REPEAT_OVERLAP for earlier in seen):
            repeats.append(n)
        seen.append(words)
    if repeats:
        return [f"Lines {repeats} repeat an earlier line; replace each with a new step, example or detail."]
    return []


def _length_issues(script: DialogueScript, req: ScriptRequirements) -> List[str]:
    out = []
    n, words = len(script.lines), script.word_count
    if n < req.min_lines:
        add = req.min_lines - n + 1
        out.append(f"Only {n} LINE tags: ADD {add} NEW LINE tags (so {n + add} in total). Insert them before "
                   f"the punchline as a concrete example exchange (asker asks, explainer walks through a "
                   f"tiny real case) and a common-mistake exchange. Keep every existing line.")
    elif n > req.max_lines:
        out.append(f"{n} LINE tags is too long; cut to at most {req.max_lines}.")
    if words < req.min_words:
        out.append(f"Only {words} spoken words; the reel needs {req.min_words}-{req.max_words} "
                   f"(about {req.min_words - words} more), mostly in the explainer's lines.")
    elif words > req.max_words:
        out.append(f"{words} spoken words is too long; cut to at most {req.max_words}.")
    long_lines = [i + 1 for i, line in enumerate(script.lines) if len(line.text.split()) > 32]
    if long_lines:
        out.append(f"Lines {long_lines} are over 30 words; split them into shorter exchanges.")
    return out


def _visual_issues(script: DialogueScript, req: ScriptRequirements) -> List[str]:
    out = []
    for n, v in enumerate(script.visuals, 1):
        steps = len(v.content.splitlines())
        if v.kind in ("flow", "layers") and steps > req.max_diagram_steps:
            out.append(f"VISUAL {n} ({v.kind}) has {steps} steps; merge them into {req.max_diagram_steps} so it is readable.")
        if v.kind == "icons" and steps < 2:
            out.append(f"VISUAL {n} (icons) shows one icon, which leaves the card empty; give it two or three, "
                       f"or use a keypoint.")
    images = [v for v in script.visuals if v.kind == "image"]
    if images and not req.allow_images:
        out.append(f"{len(images)} image VISUAL(s) used, but this reel allows only drawn visuals: replace each "
                   f"with a flow, layers or keypoint VISUAL that shows the same idea.")
    if not req.allow_code and any(v.kind in ("code", "highlight") for v in script.visuals):
        out.append("This topic has no code worth showing: replace every code and highlight VISUAL with a "
                   "flow, layers or keypoint VISUAL.")
    if len(script.visuals) < req.min_visuals:
        out.append(f"Only {len(script.visuals)} VISUAL tags; add more so there are {req.min_visuals}-{req.max_visuals}.")
    if script.longest_visual_gap > MAX_LINES_PER_VISUAL:
        out.append(f"One VISUAL stays on screen for {script.longest_visual_gap} lines; add a new VISUAL "
                   f"at least every two lines, including near the end.")
    else:
        stale = _longest_visual_words(script)
        if stale > MAX_WORDS_PER_VISUAL:
            out.append(f"One VISUAL stays on screen for about {stale} spoken words (~{stale / 2.8:.0f} s); "
                       f"add another VISUAL inside that stretch.")
    for v in script.visuals:
        if v.kind in ("flow", "layers") and len(v.content.splitlines()) > MAX_DIAGRAM_STEPS:
            out.append(f"A {v.kind} VISUAL has {len(v.content.splitlines())} steps; the card fits "
                       f"{MAX_DIAGRAM_STEPS}. Merge steps or split it into two VISUALs (never drop one).")
        query = re.sub(r"\s+(diagram|flowchart|visualization|infographic|architecture|formula)$", "",
                       v.content.strip(), flags=re.I)
        if v.kind == "image" and v.caption and _describes_the_picture(v.caption, query):
            out.append(f'Image caption "{v.caption}" just describes the picture; write what the viewer '
                       f"learns from it in 2-5 words.")
    return out


def _describes_the_picture(caption: str, picture: str) -> bool:
    caption_words = set(_words(caption))
    if not caption_words:
        return False
    return len(caption_words & set(_words(picture))) / len(caption_words) >= CAPTION_DESCRIPTION_OVERLAP


def _longest_visual_words(script: DialogueScript) -> int:
    """Most spoken words under a single visual (lines alone can hide long stretches)."""
    starts = sorted({v.line_index for v in script.visuals} | {0}) + [len(script.lines)]
    return max((sum(len(l.text.split()) for l in script.lines[a:b]) for a, b in zip(starts, starts[1:])),
               default=0)


MAX_CODE_LINES = 12
MAX_CODE_LINE_CHARS = 46


def code_fits_a_phone(code: str) -> bool:
    rows = code.splitlines()
    return len(rows) <= MAX_CODE_LINES and all(len(row) <= MAX_CODE_LINE_CHARS for row in rows)


def _code_issues(script: DialogueScript) -> List[str]:
    out = []
    last_code = None
    for v in script.visuals:
        if v.kind == "code":
            last_code = v
            n = len(v.content.splitlines())
            if n < 3:
                out.append("A code VISUAL is only a stub; show real, working code (3-12 lines) or drop it.")
            if not code_fits_a_phone(v.content):
                out.append("A code VISUAL is too big for a phone; keep it to 12 lines of at most 44 characters.")
            checker = _SYNTAX_CHECKERS.get(v.lang)
            if checker:
                try:
                    checker(v.content)
                except SyntaxError as e:
                    out.append(f"The {v.lang} code has a syntax error ({e.msg}, line {e.lineno}); fix it.")
        elif v.kind == "highlight":
            if last_code is None:
                out.append("A highlight VISUAL appears before any code VISUAL; put the code first.")
                continue
            n = len(last_code.content.splitlines())
            lines = parse_line_numbers(v.content)
            if not lines or max(lines) > n:
                out.append(f'Highlight lines="{v.content}" do not exist in the {n}-line code above; '
                           f"point at the lines being explained.")
    return out


def _delivery_issues(script: DialogueScript) -> List[str]:
    return _emotion_issues(script) + _intro_issues(script) + _spoken_text_issues(script)


def _emotion_issues(script: DialogueScript) -> List[str]:
    run, previous = 1, None
    for line in script.lines:
        run = run + 1 if line.emotion == previous else 1
        previous = line.emotion
        if run > MAX_SAME_EMOTION_RUN:
            return [f'Emotion "{line.emotion}" is used {run} times in a row; vary the delivery.']
    return _one_note_speakers(script)


def _one_note_speakers(script: DialogueScript) -> List[str]:
    """A character who plays most of their lines with one emotion sounds and looks flat."""
    out = []
    for speaker in script.cast:
        emotions = [line.emotion for line in script.lines if line.speaker == speaker]
        if len(emotions) < MIN_LINES_FOR_VARIETY:
            continue
        common = max(set(emotions), key=emotions.count)
        if emotions.count(common) / len(emotions) > MAX_SHARE_OF_ONE_EMOTION:
            out.append(f'{speaker} plays {emotions.count(common)} of {len(emotions)} lines "{common}"; '
                       f"give their lines more varied emotions (and words to match).")
    return out


def _intro_issues(script: DialogueScript) -> List[str]:
    if script.lines and re.search(r"\b(hey guys|welcome back|in this video)\b", script.lines[0].text, re.I):
        return ["Line one is an intro; open with a hook instead."]
    return []


def _spoken_text_issues(script: DialogueScript) -> List[str]:
    """Text the voice would read badly. Leaked tag markup is reported on its own,
    since its fix (close the tags) differs from rewording symbols."""
    out = []
    leaked = [n for n, line in enumerate(script.lines, 1) if has_leaked_markup(line.text)]
    unspeakable = [n for n, line in enumerate(script.lines, 1)
                   if n not in leaked and _UNSPEAKABLE.search(line.text)]
    if leaked:
        out.append(f"Lines {leaked} contain tag markup (VISUAL/LINE, type=, speaker=) inside the spoken "
                   f"text; close every <LINE> with </LINE> and put each VISUAL in its own tag.")
    if unspeakable:
        out.append(f"Lines {unspeakable} contain code, hex or symbols the voice can't say naturally; "
                   f"write them as spoken words (show the code in a VISUAL instead).")
    return out


# Tag text left inside a spoken line: the voice would read "VISUAL type equals image..." aloud.
_LEAKED_MARKUP = re.compile(r"\b(?:VISUAL|LINE)\s+\w+\s*=|\b(?:type|speaker|emotion|caption|lang)\s*=\s*[\"']")


def has_leaked_markup(text: str) -> bool:
    return bool(_LEAKED_MARKUP.search(text))


# Hex literals, identifiers with underscores/brackets, operators: fine on a card, awkward when spoken.
_UNSPEAKABLE = re.compile(
    r"\b0x[0-9a-f]+\b"        # hex literals
    r"|\w+_\w+"               # snake_case identifiers
    r"|\w+\[\w*\]"            # indexing: arr[i]
    r"|[=<>{}\[\]^/\\]"       # operators and brackets
    r"|\b\w+\(\)"             # calls: foo()
    r"|(?<![\w-])--?[a-z]",   # command-line flags: -b, --no-ff (not 'fast-forward')
    re.I,
)


def _quiet_cast(script: DialogueScript) -> List[str]:
    """In a group scene everyone has to take part."""
    if len(script.cast) < 3:
        return []
    spoken = [line.speaker for line in script.lines]
    return [f"{member.title()} speaks {spoken.count(member)} time(s); give them at least "
            f"{MIN_LINES_IN_A_GROUP} lines that move the conversation on."
            for member in script.cast if spoken.count(member) < MIN_LINES_IN_A_GROUP]


def _role_issues(script: DialogueScript) -> List[str]:
    """The first cast member asks; if they start explaining, the format falls apart."""
    if len(script.cast) < 2 or not script.lines:
        return []
    asker = script.cast[0]
    asker_lines = [(i, l) for i, l in enumerate(script.lines) if l.speaker == asker]
    share = sum(len(l.text.split()) for _, l in asker_lines) / max(1, script.word_count)
    statements = [i + 1 for i, l in asker_lines
                  if len(l.text.split()) >= ASKER_STATEMENT_WORDS and "?" not in l.text]
    out = []
    if script.lines[0].speaker != asker:
        out.append(f"Line 1 is {script.lines[0].speaker.title()}'s, answering a question nobody asked; "
                   f"open with {asker.title()}'s question.")
    if share > MAX_ASKER_SHARE:
        out.append(f"{asker.title()} (the asker) speaks {share:.0%} of the words; keep it under "
                   f"{MAX_ASKER_SHARE:.0%} and let the explainer carry the content.")
    explained = [(i + 1, len(l.text.split())) for i, l in enumerate(script.lines) if l.speaker != asker]
    thin = [number for number, words in explained if words < THIN_EXPLANATION_WORDS]
    if len(thin) > len(explained) * MAX_SHARE_OF_THIN_EXPLANATIONS:
        out.append(f"Explainer lines {thin} are too thin to teach anything. Rewrite each as {THIN_EXPLANATION_WORDS} to 22 "
                   f"words with one NEW specific fact: what happens, an example, or a number.")
    if len(statements) > MAX_ASKER_STATEMENTS:
        out.append(f"{asker.title()} explains things in lines {statements}; the asker should ask, guess "
                   f"wrong or react. Give those explanations to the explainer.")
    return out

