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
from config.icons import available_icons
from config.relationships import relationship_notes
from core.script_model import EMOTIONS, MAX_DIAGRAM_STEPS, DialogueLine, DialogueScript, Visual  # noqa: F401 (re-exported)
from core.comedy_review import ComedyEditor, apply_punch_ups
from core.targeted_fixes import TargetedFixer, parse_flags
from core.fact_check import FactChecker
from providers.llm.retry import invoke_with_retry
from core.script_parser import parse_dialogue, parse_visual_tag
from core.script_review import (MAX_LINES_PER_VISUAL, ScriptRequirements, borrowed_catchphrases,
                                code_fits_a_phone, find_issues, has_leaked_markup)

log = logging.getLogger(__name__)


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
  B: I know. I've seen your phone.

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


VISUAL_ATTEMPTS = 3
ROOM_FOR_JOKES = 1.15          # a punched-up script may run this much over its word budget

VISUAL_GAP_REQUEST = """\
These lines of the script all play under one on-screen card, which is too long
for a reel:

{lines}

Write ONE new VISUAL tag to show while they are spoken: what the viewer should
see to understand them. Prefer type="icons", "flow", "layers" or "keypoint" (drawn, always
correct); use type="image" only for an analogy. Same VISUAL rules as before.
Output only the VISUAL tag."""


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


REVISION_REQUEST = """\
You are now the script editor. An automatic review of your draft found these problems:

{issues}

Rewrite the WHOLE script so every problem is fixed, keeping what already works
(the hook, the jokes, the analogy). Double-check the facts while you are at it.
Output ONLY the corrected script in exactly the same TITLE / DIALOGUE format.
"""


GROUP_ROLES = """
- This is a group scene: every one of {cast} speaks at least twice. Nobody takes turns
  in a fixed order; they interrupt, take sides and answer whoever spoke last. Split the
  explanation between the explainers, each adding something new in their own way."""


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


class DialogueWriter:
    """Writes a DialogueScript for a topic: draft, review against hard rules, revise.

    1. Draft: one LLM call with the full creative brief (SYSTEM_PROMPT).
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
        system = self._system_prompt(cast, req)
        if not req.allow_code:
            system += NO_CODE_RULE
        if not req.allow_images:
            system += DRAWN_ONLY_RULE
        elif req.generated_images:
            system += GENERATED_IMAGE_RULE
        if req.max_diagram_steps < MAX_DIAGRAM_STEPS:
            system += SHORT_CARDS_RULE.format(steps=req.max_diagram_steps)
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
        best = self._without_unwanted_code(best, req)
        if best.visual_gaps(MAX_LINES_PER_VISUAL):
            best = self._fill_visual_gaps(best, system_prompt=system)      # halves each long stretch
            best = self._fill_visual_gaps(best, system_prompt=system)      # halves any still too long
            best_issues, facts_checked = find_issues(best, req), False
        best = self._ensure_fact_checked(best, best_issues, facts_checked, req, system)
        best = self._punch_up(best, req)
        best = self._fix_garbled_lines(best, req, system)
        _ensure_opening_visual(best)
        broken = [i + 1 for i, line in enumerate(best.lines) if has_leaked_markup(line.text)]
        if broken:   # voicing this would read tag text aloud: fail now, before minutes of TTS
            raise ValueError(f"The LLM's script still has tag markup in the spoken text of lines {broken} "
                             f"after {self.max_revisions} revisions. This model can't follow the format "
                             f"reliably; use a larger one (OLLAMA_MODEL_NAME in .env).")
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

    @staticmethod
    def _without_unwanted_code(script: DialogueScript, req: ScriptRequirements) -> DialogueScript:
        """Drop code (and its highlights) that survived every revision although the topic has none,
        or that is too big for a phone; the visual-gap fill then gives those lines a new card."""
        trimmed = script.without_code(lambda code: not req.allow_code or not code_fits_a_phone(code))
        if len(trimmed.visuals) < len(script.visuals):
            log.warning(f"Dropped {len(script.visuals) - len(trimmed.visuals)} unwanted code card(s)")
        return trimmed

    def _fill_visual_gaps(self, script: DialogueScript, system_prompt: str) -> DialogueScript:
        """Add one VISUAL in the middle of every stretch where a card stays up too long.

        Whole-script revisions kept missing this (docs/DECISIONS.md, D15), so each gap gets
        its own small request: "one VISUAL for these lines"."""
        for gap in reversed(script.visual_gaps(MAX_LINES_PER_VISUAL)):
            insert_at = gap.start + len(gap) // 2
            spoken = "\n".join(f"{script.lines[i].speaker}: {script.lines[i].text}" for i in gap)
            visual = self._visual_for(spoken, system_prompt)
            if visual is None:
                log.warning(f"Could not add a visual for lines {gap.start + 1}-{gap.stop}")
                continue
            visual.line_index = insert_at
            script.visuals.append(visual)
            log.info(f"Added a {visual.kind} visual at line {insert_at + 1} (lines {gap.start + 1}-{gap.stop} "
                     f"shared one card)")
        script.visuals.sort(key=lambda v: v.line_index)
        return script

    def _visual_for(self, spoken: str, system_prompt: str) -> Optional[Visual]:
        """A new card for these spoken lines, or None if the model never gives a usable one."""
        messages = [SystemMessage(content=system_prompt),
                    HumanMessage(content=VISUAL_GAP_REQUEST.format(lines=spoken))]
        for _ in range(VISUAL_ATTEMPTS):
            raw = self._invoke(messages)
            visual = parse_visual_tag(raw)
            if visual and visual.kind != "highlight":
                return visual
            log.info(f"  unusable visual: {raw[:200]!r}")
        return None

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
            if len(cast) > 2:
                roles += GROUP_ROLES.format(cast=", ".join(cast))
            explainer_word, interruptions = "explainer", "the asker interrupting"
            turn_taking = ("Alternate speakers; the explainer may take two lines in a row only "
                           "when the asker would naturally stay quiet.")
        return SYSTEM_PROMPT.format(
            cast_block=_cast_block(cast),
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


def _ensure_opening_visual(script: DialogueScript) -> None:
    """The hook needs something on screen from the very first frame."""
    if not script.visuals or script.visuals[0].line_index > 0:
        script.visuals.insert(0, Visual("keypoint", script.title or script.topic, 0))
