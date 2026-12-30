"""
The Tone coach: the plain conversation in the characters' own way of talking, one line at a time.

Only the wording changes. The model is shown how the character says a few plain sentences about other things
(Character.ways_of_saying) and then gets the next plain line. Code checks every answer against the plain line, and
after ATTEMPTS the plain line is kept, so the conversation's order, facts and logic never depend on this step.
"""

import logging
import re
from typing import List, Literal, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from config.characters import CHARACTERS
from core.script_model import EMOTIONS, DialogueLine, DialogueScript
from core.script_parser import clean_spoken
from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

ATTEMPTS = 2
EXTRA_WORDS = 5         # how much longer than the plain line the character may be
SHORTEST = 0.7          # the share of the plain line's length the character must keep
SHARED_WORDS = 0.7      # the share of the plain line's telling words the character must keep
COPIED_WORDS = 4        # this many words in a row from an example count as copied
REPEATED_WORDS = 3      # this many of the character's own words in a row, said before, make a line sound canned
LOGIC_WORDS = {"if", "but", "unless", "only", "first", "then", "without"}   # what ties a line to the others
_QUESTION_WORDS = {"what", "how", "why", "does", "the"}   # in a topic, but not its name
_REFUSALS = {"no", "not", "never", "wrong", "false", "incorrect"}

REQUEST = """\
Reword sentences so that they sound like {name}. {name} is {persona}

Reword only: do not answer the sentence, do not comment on it, and add no new fact, person, object or story. Keep its
information, its numbers (as digits), its technical words, and words like "first", "then", "but" and "because". A question stays a question, and no stays no. At most {longest} words, and
someone who hears it once understands it.

{examples}

Now this one. It comes from a talk about {topic}, {place}.
{avoid}
Plain: {text}
{name}:"""

EMOTIONS_REQUEST = """\
This is the script of a short video about {topic}:

{script}

With which feeling is each of the {count} lines said? The feeling fits the words of the line, and changes often: never
the same one more than twice in a row."""


class Feelings(BaseModel):
    feelings: List[Literal[tuple(EMOTIONS)]] = Field(description="The feeling of every line, in order")


class ToneCoach:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def rewrite(self, plain: DialogueScript) -> DialogueScript:
        """The same conversation, every line in its speaker's own way of talking and with the feeling it is said with."""
        spoken: List[DialogueLine] = []
        for line in plain.lines:
            spoken.append(self._in_character(line, spoken, plain.topic))
            log.info(f"  {line.speaker}: {line.text}  =>  {spoken[-1].text}")
        script = DialogueScript(plain.topic, plain.cast, plain.title, spoken)
        self._add_feelings(script)
        return script

    def _in_character(self, line: DialogueLine, spoken: List[DialogueLine], topic: str) -> DialogueLine:
        """`line` as its speaker says it, after the lines already `spoken`."""
        said = [earlier for earlier in spoken if earlier.speaker == line.speaker]
        rejected: List[str] = []
        for _ in range(ATTEMPTS):
            request = _request(line, spoken, topic, [_opening(text) for text in [*(s.text for s in said), *rejected]])
            answer = (invoke_with_retry(self.llm, [HumanMessage(content=request)]).content or "").strip()
            text = clean_spoken(answer.splitlines()[0] if answer else "")
            problem = _problem(text, line, said, topic)
            if problem is None:
                return DialogueLine(line.speaker, "neutral", text)
            log.info(f"  not used ({problem}): {text}")
            rejected.append(text)
        return line

    def _add_feelings(self, script: DialogueScript) -> None:
        """Each line's emotion, chosen with the whole script in view and only from those the voices and faces know."""
        rows = [f"{number}. {CHARACTERS[line.speaker].name}: {line.text}" for number, line in enumerate(script.lines, 1)]
        request = EMOTIONS_REQUEST.format(topic=script.topic, script="\n".join(rows), count=len(rows))
        answer = invoke_with_retry(structured(self.llm, Feelings), [HumanMessage(content=request)])
        for line, feeling in zip(script.lines, answer.feelings):
            line.emotion = feeling


def _request(line: DialogueLine, spoken: List[DialogueLine], topic: str, openings: List[str]) -> str:
    member = CHARACTERS[line.speaker]
    examples = "\n\n".join(f"Plain: {plain}\n{member.name}: {said}" for plain, said in member.ways_of_saying)
    return REQUEST.format(name=member.name, persona=member.persona, topic=topic, text=line.text, examples=examples,
                          longest=len(line.text.split()) + 2,
                          place=f'right after someone said: "{spoken[-1].text}"' if spoken else "and it is the first thing said",
                          avoid=f"Do not start with: {'; '.join(openings)}.\n" if openings else "")


def _problem(text: str, plain: DialogueLine, said: List[DialogueLine], topic: str) -> Optional[str]:
    """Why a rewritten line cannot be used, or None if it can."""
    from services.voice_samples import copied_from_recording

    if len(text.split()) > len(plain.text.split()) + EXTRA_WORDS:
        return "too long"
    if len(text.split()) < SHORTEST * len(plain.text.split()):
        return "too short, something is missing"
    if set(re.findall(r"\d+", text)) != set(re.findall(r"\d+", plain.text)):
        return "the numbers changed"
    if plain.text.endswith("?") and ("?" not in text or _words(text)[:1] in (["yes"], ["no"])):
        return "it must stay a question"
    if "?" not in plain.text and "?" in text:
        return "it must stay a statement"
    if _words(plain.text)[:1] == ["no"] and not _REFUSALS & set(_words(text)):
        return "it no longer says no"
    if _is_negative(plain.text) and not _is_negative(text):
        return "it lost its not or never"
    lost = (LOGIC_WORDS | _names_in(topic)) & set(_words(plain.text)) - set(_words(text))
    if lost:
        return f"it must keep: {', '.join(sorted(lost))}"
    if _added_claims(text, plain):
        return "it adds a sentence that the plain line does not say"
    telling = _telling_words(plain.text)
    if telling and len(telling & _telling_words(text)) / len(telling) < SHARED_WORDS:
        return "it says something else"
    if copied_from_recording(text, plain.speaker):
        return "it copies the recording"
    if _new_runs(text, plain.text, COPIED_WORDS) & _runs(_examples(plain.speaker), COPIED_WORDS):
        return "it copies an example"
    if any(_new_runs(text, plain.text, REPEATED_WORDS) & _runs(line.text, REPEATED_WORDS) for line in said):
        return "it repeats an expression from an earlier line"
    if any(_opening(text) == _opening(line.text) for line in said):
        return f'an earlier line already starts with "{_opening(text)}"'
    return None


def _is_negative(text: str) -> bool:
    return any(word in ("no", "not", "never", "nothing", "cannot") or word.endswith("n't") for word in _words(text))


def _names_in(topic: str) -> set:
    """The words of a topic that name it: "binary" and "search", not "what" or "is"."""
    return {word for word in _words(topic) if len(word) > 2} - _QUESTION_WORDS


def _added_claims(text: str, plain: DialogueLine) -> List[str]:
    """The sentences that share no telling word with the plain line, except the character's own tags ("That is all.")."""
    known = _telling_words(plain.text)
    tags = _examples(plain.speaker)
    return [sentence for sentence in re.findall(r"[^.!?]+[.!?]", text)
            if _telling_words(sentence) and not _telling_words(sentence) & known and sentence.strip() not in tags]


def _telling_words(text: str) -> set:
    """The words that carry a line's meaning: the longer ones, cut short so that "stores" matches "stored"."""
    return {word[:4] for word in re.findall(r"[a-z]{4,}", text.lower())}


def _examples(speaker: str) -> str:
    return " / ".join(in_character for _, in_character in CHARACTERS[speaker].ways_of_saying)


def _new_runs(text: str, plain: str, length: int) -> set:
    """The runs of words that the rewording brought in, rather than took from the plain line."""
    return _runs(text, length) - _runs(plain, length)


def _runs(text: str, length: int) -> set:
    """Every `length` words in a row."""
    words = _words(text)
    return {tuple(words[i:i + length]) for i in range(len(words) - length + 1)}


def _opening(text: str) -> str:
    """The first two words, which are what makes several lines sound alike."""
    return " ".join(_words(text)[:2])


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower())
