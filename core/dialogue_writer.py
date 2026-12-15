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
import re
from dataclasses import replace
from typing import Callable, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config.characters import CHARACTERS
from core.script_model import DialogueLine, DialogueScript, Visual  # noqa: F401 (re-exported)
from core.comedy_review import ComedyEditor, apply_punch_ups
from core.targeted_fixes import TargetedFixer, parse_flags
from core.fact_check import FactChecker
from providers.llm.retry import invoke_with_retry
from core.script_finishing import (ensure_opening_visual, fill_visual_gaps, refuse_leaked_markup,
                                   without_unwanted_code)
from core.script_parser import parse_dialogue
from core.script_review import MAX_LINES_PER_VISUAL, ScriptRequirements, borrowed_catchphrases, find_issues
from core.writer_prompt import REVISION_REQUEST, system_prompt

log = logging.getLogger(__name__)


CODE_QUESTION = """\
Reel topic: {topic}

Would a viewer expect to SEE real source code, a query or a terminal command in a
short explainer about this topic? YES for programming, algorithms, coding
interviews, SQL or command-line tools. NO for how a product, technology, AI model,
natural process or everyday thing works. Answer with one word: YES or NO."""


_READ_ALOUD_ROW = re.compile(r"^\W*LINE\s*(\d+)\s*:\s*(.+)$", re.I | re.M)


def _bare(text: str) -> str:
    """Only the letters and digits, for comparing sentences."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


READ_ALOUD_REQUEST = """\
Read this conversation aloud in your head, as the voice actors will:

{lines}

Name every line that is garbled, unfinished, not a real sentence someone would say,
or does not follow from the line before it. Jokes, slang, one-word reactions and
deliberate wrong guesses are fine. Exactly this form, one per line:
LINE <number>: <what is broken>
Reply NONE if every line reads naturally."""


ROOM_FOR_JOKES = 1.15          # a punched-up script may run this much over its word budget


PLAN_REQUEST = """\
Plan a 45-second comedy explainer for complete beginners. Topic: {topic}

The characters:
{cast}
{asker} asks and misunderstands; the other explains.

Answer in exactly this form:
MISUNDERSTANDING: the absurdly literal thing {asker} thinks "{topic}" means, in one sentence.
FACT 1: the one-sentence core idea, as a plain everyday comparison.
FACT 2: what actually happens first, with a concrete example a beginner has seen.
FACT 3: what happens next, and WHY it works that way.
FACT 4: a surprising true number or consequence.
FACT 5: one mistake people make, or one tip they can use today.
PUNCHLINE: {asker}'s last line, which still clings to the misunderstanding.

Every fact must be specific and true. "Computers working together" is too vague;
"your photo is copied onto three machines, so one can catch fire and you keep it" is specific."""


PLAN_NOTE = """\
Topic: {topic}

Build the script on this plan. Each fact becomes one explainer line of 10 to 22 words, in this
order; each asker line reacts to the fact before it through the misunderstanding:

{plan}"""


class DialogueWriter:
    """Writes a DialogueScript for a topic: draft, review against hard rules, revise.

    1. Draft: one LLM call with the full creative brief (core/writer_prompt.py).
    2. Review: core.script_review.find_issues checks length, visual pacing,
       code validity, highlight ranges and delivery variety; once those pass,
       core.fact_check has a strict reviewer look for technical errors.
    3. Revise: the issues are sent back as an editor's notes; repeat until the
       script is clean or the revision budget is spent. The best version wins.
    4. Punch up: core.comedy_review names the flat or out-of-character lines; one
       more revision rewrites them, kept only if structure and facts still hold.
    """

    def __init__(self, llm: BaseChatModel, max_drafts: int = 3, max_revisions: int = 3, fact_check: bool = True,
                 punch_up: bool = True, reviewer_llm: Optional[BaseChatModel] = None):
        """reviewer_llm: the model for the fact check and the comedy review (default: `llm`),
        e.g. one that thinks before answering."""
        self.llm = llm
        self.max_drafts = max_drafts
        self.max_revisions = max_revisions
        self.reviewer = reviewer_llm or self.llm
        self.fact_checker = FactChecker(self.reviewer) if fact_check else None
        self.comedy_editor = ComedyEditor(self.reviewer) if punch_up else None

    def generate(self, topic: str, cast: List[str], req: Optional[ScriptRequirements] = None,
                 saved_draft: Optional[DialogueScript] = None,
                 save_draft: Callable[[DialogueScript], None] = lambda script: None) -> DialogueScript:
        """`saved_draft`: carry on from this draft of an interrupted run instead of writing a new one.
        `save_draft` is called with the best draft so far whenever there is a better one."""
        req = req or ScriptRequirements()
        cast = self._validate_cast(cast)
        if req.allow_code:
            req = replace(req, allow_code=self._topic_shows_code(topic))
        system = system_prompt(cast, req)
        messages = [SystemMessage(content=system), HumanMessage(content=self._brief(topic, cast))]

        if saved_draft:
            script, raw = saved_draft, saved_draft.to_markup()
        else:
            script, raw = self._draft(messages, topic, cast)
        save_draft(script)
        issues = self._review(script, req)
        self._report("Draft", script, issues)

        best, best_issues = script, issues
        for revision in range(1, self.max_revisions + 1):
            if not issues:
                break
            notes = REVISION_REQUEST.format(issues="\n".join(f"- {issue}" for issue in issues))
            # Only the latest draft is sent back: earlier ones cost memory and add nothing.
            raw = self._invoke(messages + [AIMessage(content=raw), HumanMessage(content=notes)])
            if not raw:
                break
            revised = parse_dialogue(raw, topic, cast)
            if revised.lines == script.lines and revised.visuals == script.visuals:
                log.info(f"Revision {revision} changed nothing; stopping here")
                break
            script = revised
            issues = self._review(script, req)
            self._report(f"Revision {revision}", script, issues)
            if script.lines and len(issues) <= len(best_issues):
                best, best_issues = script, issues
                save_draft(best)

        # A clean script passed the fact check inside the loop; anything else still needs one.
        facts_checked = not best_issues
        best = without_unwanted_code(best, req)
        if best.visual_gaps(MAX_LINES_PER_VISUAL):
            best = fill_visual_gaps(self.llm, best, system)      # halves each long stretch
            best = fill_visual_gaps(self.llm, best, system)      # halves any still too long
            best_issues, facts_checked = find_issues(best, req), False
        best = self._ensure_fact_checked(best, best_issues, facts_checked, req, system)
        best = self._punch_up(best, req)
        best = self._fix_garbled_lines(best, req, system)
        ensure_opening_visual(best)
        refuse_leaked_markup(best)
        return best

    def _ensure_fact_checked(self, best: DialogueScript, best_issues: List[str], facts_checked: bool,
                             req: ScriptRequirements, system_prompt: str) -> DialogueScript:
        """Make sure the chosen script was fact-checked (the loop only reaches the fact check once
        the structure is clean, and visuals may have been added since), then fix what it finds."""
        if not self.fact_checker:
            return best
        findings = [issue for issue in best_issues if issue.startswith("Fact check")]
        if not facts_checked and not findings:
            findings = self.fact_checker.review(best)
        if not findings:
            if best_issues:
                log.warning(f"Facts check out; using the best version with {len(best_issues)} minor issue(s) left.")
            return best
        return self._fix_facts(best, findings, req, system_prompt)

    def _fix_facts(self, script: DialogueScript, findings: List[str], req: ScriptRequirements,
                   system_prompt: str) -> DialogueScript:
        """Correct only the flagged lines and visuals; keep the result if the structure is no
        worse and fewer of them are still flagged. A complaint about anything else was there
        before the fix too, so it does not count against it."""
        log.info(f"Fixing {len(findings)} factual problem(s) line by line")
        fixed = TargetedFixer(self.llm, system_prompt).fix(script, findings)
        if len(find_issues(fixed, req)) > len(find_issues(script, req)):
            log.warning("The factual fixes would have broken the structure; kept the previous version. "
                        "Review before publishing:\n  " + "\n  ".join(findings))
            return script
        remaining = self.fact_checker.review(fixed)
        corrected = _flagged_places(findings)
        still_wrong = _flagged_places(remaining) & corrected
        if len(still_wrong) >= len(corrected):
            log.warning("The factual fixes did not help; kept the previous version. "
                        "Review before publishing:\n  " + "\n  ".join(findings))
            return script
        log.info(f"Fixed {len(corrected) - len(still_wrong)} factual problem(s)")
        if remaining:
            log.warning("Still to review before publishing:\n  " + "\n  ".join(remaining))
        return fixed

    def _punch_up(self, best: DialogueScript, req: ScriptRequirements) -> DialogueScript:
        """Swap in the comedy editor's funnier lines. Kept only if the structure is no worse
        and the facts still check out."""
        if not self.comedy_editor:
            return best
        punch_ups = self.comedy_editor.review(best, must_fix=borrowed_catchphrases(best))
        req = replace(req, max_words=round(req.max_words * ROOM_FOR_JOKES))
        punched = best
        for punch_up in punch_ups:      # one at a time: a bad one must not sink the good ones
            candidate = apply_punch_ups(punched, [punch_up])
            if len(find_issues(candidate, req)) > len(find_issues(punched, req)):
                log.info(f"  punch-up of line {punch_up.line_number} would break the structure; skipped")
                continue
            punched = candidate
        if punched is best:
            return best
        if self.fact_checker and self.fact_checker.review(punched):
            log.warning("Punch-up introduced factual problems; kept the previous version")
            return best
        log.info("Applied the comedy punch-up")
        return punched

    def _fix_garbled_lines(self, script: DialogueScript, req: ScriptRequirements,
                           system_prompt: str) -> DialogueScript:
        """A last read-aloud pass: rewrite lines that do not make sense when spoken."""
        numbered = "\n".join(f"LINE {i + 1} {line.speaker}: {line.text}" for i, line in enumerate(script.lines))
        answer = self._ask(self.reviewer, READ_ALOUD_REQUEST.format(lines=numbered))
        spoken = {_bare(line.text) for line in script.lines}
        flagged = [f"LINE {number}: {problem}" for number, problem in _READ_ALOUD_ROW.findall(answer)
                   if _bare(problem) not in spoken]      # quoting a line back names no problem
        if not flagged:
            return script
        log.info(f"Read-aloud check: {len(flagged)} line(s) to rewrite")
        for row in flagged:
            log.info(f"  - {row}")
        fixed = TargetedFixer(self.llm, system_prompt).fix(script, flagged)
        if len(find_issues(fixed, req)) > len(find_issues(script, req)):
            log.warning("The read-aloud rewrites would have broken the structure; kept the previous version")
            return script
        if self.fact_checker and self.fact_checker.review(fixed):
            log.warning("The read-aloud rewrites introduced factual problems; kept the previous version")
            return script
        return fixed

    def _brief(self, topic: str, cast: List[str]) -> str:
        """What to write about: the topic, with a lesson plan so the script has something to teach."""
        if len(cast) < 2:
            return f"Topic: {topic}"
        people = "\n".join(f"- {CHARACTERS[key].persona}" for key in cast)
        plan = self._ask(self.reviewer, PLAN_REQUEST.format(topic=topic, cast=people, asker=CHARACTERS[cast[0]].name))
        if "FACT 1" not in plan:
            return f"Topic: {topic}"
        log.info(f"Lesson plan:\n{plan.strip()}")
        return PLAN_NOTE.format(topic=topic, plan=plan.strip())

    def _topic_shows_code(self, topic: str) -> bool:
        """Whether real code belongs on screen. Assumed yes if the model gives no clear answer."""
        answer = self._ask(self.llm, CODE_QUESTION.format(topic=topic))
        shows_code = not answer.strip().upper().startswith("NO")
        log.info(f"Code on screen for this topic: {'yes' if shows_code else 'no'}")
        return shows_code

    @staticmethod
    def _ask(llm: BaseChatModel, question: str) -> str:
        """One question to a model; an empty answer if it is unavailable."""
        try:
            return invoke_with_retry(llm, [HumanMessage(content=question)]).content or ""
        except Exception as e:
            log.warning(f"The model could not answer ({e}); skipping that check")
            return ""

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
        unknown = [c for c in cast if c not in CHARACTERS]
        if unknown:
            raise KeyError(f"Unknown cast member(s) {unknown}. Available: {list(CHARACTERS)}")
        if not cast:
            raise ValueError("The cast needs at least one character.")
        return cast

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


def _flagged_places(findings: List[str]) -> set:
    """Which lines and visuals the findings point at, e.g. {("LINE", 5)}."""
    return {(flag.kind, flag.number) for flag in parse_flags(findings)}

