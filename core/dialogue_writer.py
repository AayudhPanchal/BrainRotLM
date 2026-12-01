"""
Dialogue Writer — turns a topic into a two-character explainer conversation.

Format (brainrot "explainer duo" style): one character is clueless/curious and
drives the questions, the other explains. Each line carries an emotion tag
that the TTS stage uses to shape delivery, and VISUAL tags schedule on-screen
graphics at specific points in the conversation:

    image      web diagram + caption
    code       code snippet in an editor window
    highlight  the last code snippet again, with the lines being discussed lit up
    keypoint   big takeaway text ("O(n) time · O(n) space")
"""

import logging
from typing import List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from contracts.llm_contract import LLM
from core.script_model import EMOTIONS, DialogueLine, DialogueScript, Visual  # noqa: F401 (re-exported)
from core.fact_check import FactChecker
from providers.llm.retry import invoke_with_retry
from core.script_parser import parse_dialogue
from core.script_review import ScriptRequirements, find_issues

log = logging.getLogger(__name__)


# How each character behaves in a conversation. The first cast member is the
# "asker"; everyone else explains. Personas are written so either role works.
DIALOGUE_PERSONAS = {
    "michael": (
        "Michael Scott: the regional manager who thinks he already knows "
        "everything. Confidently wrong, gets hyped easily, makes awkward "
        "analogies about the office, friendship, or improv, and loves to take "
        "credit once he finally gets it."
    ),
    "dwight": (
        "Dwight Schrute: intense, competitive know-it-all. Corrects people with "
        "brutal precision, treats every topic like a survival skill, and "
        "occasionally mentions beets, the farm, karate, or being assistant "
        "to the regional manager. Condescending but genuinely accurate."
    ),
    "jim": (
        "Jim Halpert: dry, sarcastic, and actually smart. Explains things in "
        "the simplest possible way, teases the other person, and lands "
        "understated jokes."
    ),
    "creed": (
        "Creed Bratton: says bizarre, shady non-sequiturs about his past, but "
        "every so often drops a surprisingly sharp, correct insight."
    ),
}

SYSTEM_PROMPT = """\
You write viral short-form explainer reels (TikTok / Instagram Reels) in the
"two characters explain a topic" brainrot format. The video is a conversation
between characters from The Office, voiced by text-to-speech, over gameplay
footage, with diagrams, code and key takeaways shown on screen.

Topics are anything in computer science: algorithms and data structures,
coding interview problems, programming languages, operating systems,
networking, databases, distributed systems and system design, computer
architecture, compilers, security, machine learning and AI, and more.
Be technically accurate — viewers are developers and students.

CAST:
{cast_block}

ROLES:
{roles}

STRUCTURE (keep it moving — no intros, no "hey guys"):
1. Hook — line one is a dramatic question, wrong claim, or bold statement.
2. The {explainer_word} reacts and gives the one-sentence core idea.
3. An analogy that makes it click.
4. How it actually works, step by step, with {interruptions}.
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
Prefer flow / layers / keypoint over a searched image whenever they can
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


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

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


DRAWN_ONLY_RULE = """
DRAWN VISUALS ONLY: do NOT use type="image" at all. Show every idea with
type="flow", "layers", "code", "highlight" or "keypoint" — the video draws
those itself, so they are always correct.
"""


REVISION_REQUEST = """\
You are now the script editor. An automatic review of your draft found these problems:

{issues}

Rewrite the WHOLE script so every problem is fixed, keeping what already works
(the hook, the jokes, the analogy). Double-check the facts while you are at it.
Output ONLY the corrected script in exactly the same TITLE / DIALOGUE format.
"""


class DialogueWriter:
    """Writes a DialogueScript for a topic: draft, review against hard rules, revise.

    1. Draft: one LLM call with the full creative brief (SYSTEM_PROMPT).
    2. Review: core.script_review.find_issues checks length, visual pacing,
       code validity, highlight ranges and delivery variety; once those pass,
       core.fact_check has a strict reviewer look for technical errors.
    3. Revise: the issues are sent back as an editor's notes; repeat until the
       script is clean or the revision budget is spent. The best version wins.
    """

    def __init__(self, llm_provider: LLM, max_drafts: int = 3, max_revisions: int = 3, fact_check: bool = True):
        self.llm = llm_provider.get_model()
        self.max_drafts = max_drafts
        self.max_revisions = max_revisions
        self.fact_checker = FactChecker(self.llm) if fact_check else None

    def generate(self, topic: str, cast: List[str], req: Optional[ScriptRequirements] = None) -> DialogueScript:
        req = req or ScriptRequirements()
        cast = self._validate_cast(cast)
        system = self._system_prompt(cast, req)
        if not req.allow_images:
            system += DRAWN_ONLY_RULE
        messages = [SystemMessage(content=system), HumanMessage(content=f"Topic: {topic}")]

        script, raw = self._draft(messages, topic, cast)
        issues = self._review(script, req)
        self._report("Draft", script, issues)

        best, best_issues = script, issues
        for revision in range(1, self.max_revisions + 1):
            if not issues:
                break
            messages += [AIMessage(content=raw),
                         HumanMessage(content=REVISION_REQUEST.format(issues="\n".join(f"- {i}" for i in issues)))]
            raw = self._invoke(messages)
            if not raw:
                break
            script = parse_dialogue(raw, topic, cast)
            issues = self._review(script, req)
            self._report(f"Revision {revision}", script, issues)
            if script.lines and len(issues) <= len(best_issues):
                best, best_issues = script, issues

        best = self._ensure_fact_checked(best, best_issues, messages, topic, cast, req)
        _ensure_opening_visual(best)
        return best

    def _ensure_fact_checked(self, best, best_issues, messages, topic, cast, req):
        """Facts are checked even when minor structural issues remained (the loop only
        reaches the fact check once the structure is clean). A factual fix is accepted
        unless it makes the structure worse."""
        if not self.fact_checker or any(i.startswith("Fact check") for i in best_issues) or not best_issues:
            if best_issues:
                log.warning(f"Using the best version with {len(best_issues)} issue(s) left.")
            return best
        findings = self.fact_checker.review(best)
        if not findings:
            log.warning(f"Facts check out; using the best version with {len(best_issues)} minor issue(s) left.")
            return best
        messages = messages + [AIMessage(content=best.to_markup()),
                               HumanMessage(content=REVISION_REQUEST.format(
                                   issues="\n".join(f"- {i}" for i in findings)))]
        raw = self._invoke(messages)
        fixed = parse_dialogue(raw, topic, cast) if raw else None
        if fixed and fixed.lines and len(find_issues(fixed, req)) <= len(best_issues):
            log.info("Applied fact-check corrections")
            return fixed
        log.warning("Fact-check corrections would have broken the structure; "
                    "kept the previous version — review the script before publishing:\n  "
                    + "\n  ".join(findings))
        return best

    # ------------------------------------------------------------------

    def _review(self, script: DialogueScript, req: ScriptRequirements) -> List[str]:
        """Structure first (cheap, deterministic); facts once the structure is sound."""
        issues = find_issues(script, req)
        if not issues and self.fact_checker:
            issues = self.fact_checker.review(script)
        return issues

    @staticmethod
    def _validate_cast(cast: List[str]) -> List[str]:
        """One cast member = monologue (narrator); two or more = dialogue (first one asks)."""
        cast = [c.lower() for c in cast]
        unknown = [c for c in cast if c not in DIALOGUE_PERSONAS]
        if unknown:
            raise KeyError(f"Unknown cast member(s) {unknown}. Available: {list(DIALOGUE_PERSONAS)}")
        if not cast:
            raise ValueError("The cast needs at least one character.")
        return cast

    @staticmethod
    def _system_prompt(cast: List[str], req: ScriptRequirements) -> str:
        asker, explainers = cast[0], cast[1:] or cast
        if len(cast) == 1:
            roles = MONOLOGUE_ROLES.format(narrator=asker)
            explainer_word, interruptions = "narrator", "rhetorical questions"
            turn_taking = "Vary line length so the narration breathes."
        else:
            roles = DIALOGUE_ROLES.format(asker=asker, explainers=" and ".join(explainers),
                                          explainer_verb="is" if len(explainers) == 1 else "are")
            explainer_word, interruptions = "explainer", "the asker interrupting"
            turn_taking = ("Alternate speakers; the explainer may take two lines in a row only "
                           "when the asker would naturally stay quiet.")
        return SYSTEM_PROMPT.format(
            cast_block="\n".join(f"- {DIALOGUE_PERSONAS[c]}" for c in cast),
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
        )

    def _invoke(self, messages) -> str:
        raw = invoke_with_retry(self.llm, messages).content
        return raw.strip() if raw else ""

    def _draft(self, messages, topic: str, cast: List[str]):
        """First draft; retried only if the model returns nothing usable."""
        for attempt in range(1, self.max_drafts + 1):
            log.info(f"Writing dialogue for '{topic}' (draft {attempt})...")
            raw = self._invoke(messages)
            script = parse_dialogue(raw, topic, cast) if raw else None
            if script and script.lines:
                return script, raw
            log.warning("LLM returned no usable dialogue, retrying...")
        raise RuntimeError("LLM did not return a usable dialogue. Try again or use a stronger model.")

    @staticmethod
    def _report(stage: str, script: DialogueScript, issues: List[str]) -> None:
        log.info(f"{stage}: {len(script.lines)} lines, {script.word_count} words, "
              f"{len(script.visuals)} visuals, {len(issues)} issue(s)")
        for issue in issues:
            log.info(f"  - {issue}")


def _ensure_opening_visual(script: DialogueScript) -> None:
    """The hook needs something on screen from the very first frame."""
    if not script.visuals or script.visuals[0].line_index > 0:
        script.visuals.insert(0, Visual("keypoint", script.title or script.topic, 0))
