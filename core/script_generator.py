"""
Script Generator — LLM-powered narration script creation.

Takes a topic string and a character voice, then uses the configured LLM to
produce a short, punchy narration script written in that character's voice
AND a set of image search queries (one per video segment) — all in a single
LLM call using a rigorous XML-tagged output format.
"""

import re
from dataclasses import dataclass, field
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage
from contracts.llm_contract import LLM


# ---------------------------------------------------------------------------
# Character voice personas — writing-style descriptions the LLM uses to
# match tone, vocabulary and cadence of each Office character.
# ---------------------------------------------------------------------------
CHARACTER_PERSONAS = {
    "michael": (
        "Write in an energetic, conversational style inspired by Michael "
        "Scott from The Office. Sound overly confident and enthusiastic, "
        "with occasional awkward analogies or slightly forced humor. "
        "Use relatable examples and simple explanations. Keep the comedy "
        "light and subtle. Prioritize clarity, pacing, and entertainment "
        "over full character roleplay."
    ),

    "dwight": (
        "Write in a sharp, authoritative style inspired by Dwight Schrute "
        "from The Office. Explain topics with intensity, certainty, and "
        "competitive energy. Occasionally reference efficiency, discipline, "
        "survival, or strategy, but keep references brief. Focus on making "
        "the topic feel important, practical, and powerful. Keep the humor "
        "dry and controlled."
    ),

    "jim": (
        "Write in a relaxed, witty style inspired by Jim Halpert from "
        "The Office. Use understated humor, light sarcasm, and conversational "
        "phrasing. Make difficult ideas feel simple and obvious. Keep the "
        "tone smart, natural, and easy to listen to. Avoid excessive jokes "
        "or obvious sitcom references."
    ),

    "creed": (
        "Write in a slightly chaotic but oddly insightful style inspired "
        "by Creed Bratton from The Office. Occasionally include strange or "
        "unexpected observations, but keep them short and relevant enough "
        "to support the explanation. The script should still feel coherent, "
        "engaging, and informative."
    ),
}

# ---------------------------------------------------------------------------
# Combined prompt: script + image search queries in one structured response.
# XML-style tags are used because they are the most reliably parsed format
# across LLM providers — less likely to be confused with markdown or JSON.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = """\
{persona}

"IMPORTANT: Write for the EAR, not the eye. Use lots of contractions. "
"Use casual connectors like 'so', 'right', 'basically'. "
"Vary sentence length naturally. No parentheticals, no abbreviations, "
"no acronyms. Spell out numbers under twenty. Write exactly how a "
"laid-back smart person actually talks."

TASK:
You must produce TWO things for a short-form social media reel:
1. A spoken narration SCRIPT
2. Exactly {segment_count} IMAGE SEARCH QUERIES

The content should feel fast, conversational, informative, and optimized
for social media retention.

─────────────────────────────────────────────
OUTPUT FORMAT — follow this EXACTLY:

<SCRIPT>
[spoken narration only]
</SCRIPT>

<QUERIES>
Q1: [first image query]
Q2: [second image query]
Q3: [third image query]
</QUERIES>

─────────────────────────────────────────────
SCRIPT STYLE:
- Sound like a smart, entertaining person explaining something.
- Prioritize clarity, pacing, curiosity, and retention.
- Keep the personality subtle and lightweight.
- Focus on teaching first, character flavor second.
- Every few sentences should either:
  * explain something,
  * increase curiosity,
  * or deliver a quick punchline.
- Use conversational spoken language, not essay writing.
- Keep the energy moving constantly.

SCRIPT RULES:
1. Stay between {min_words} and {max_words} words.
2. Open with a strong hook immediately.
3. Avoid long introductions or setup.
4. Use short, punchy sentences.
5. Explain the topic accurately and clearly.
6. Avoid excessive roleplay or character references.
7. No stage directions, quotes, labels, hashtags, emojis, or markdown.
8. End with a memorable final line or callback.
9. Optimize for TikTok/Reel spoken delivery.

TTS OPTIMIZATION (critical for audio quality):
- Use contractions everywhere: "don't" not "do not", "it's" not "it is".
- Never use parentheses or brackets — they cause awkward flattening in speech.
- Spell out numbers: "three" not "3", "fifteen" not "15".
- Avoid abbreviations and acronyms: "machine learning" not "ML".
- Use em-dashes for dramatic pauses instead of colons or semicolons.
- Write in a natural speech rhythm: short statement, then explain, then punch.
- Avoid listing more than three items in a row — it sounds monotone.
- Use rhetorical questions to create vocal variety.
- Prefer active voice over passive voice always.

IMAGE QUERY RULES (strict — follow exactly):
1. Each query MUST be 3–5 words.
2. Each query MUST contain the core technical term from the topic.
   Example: if topic is "Backpropagation in Deep Learning",
   every query must contain "backpropagation" or "neural network".
3. Each query must describe a SPECIFIC visual:
   a diagram, a chart, a formula, a flowchart, or an infographic.
4. Append one of these suffixes: "diagram", "visualization",
   "flowchart", "formula", or "infographic".
5. NEVER use character names, personality words, or vague terms.
6. NEVER use generic terms like "deep learning" or "AI" alone.
7. Think: "What image would appear in a university lecture slide
   about this specific concept?"

GOOD QUERY EXAMPLES:
- backpropagation chain rule diagram
- gradient descent loss landscape
- neural network forward pass flowchart
- convolutional filter visualization
- attention mechanism architecture diagram

BAD QUERY EXAMPLES (NEVER do these):
- deep learning explained
- cool neural network
- machine learning
- Dwight explaining math
- technology diagram

─────────────────────────────────────────────
"""


@dataclass
class ScriptResult:
    """Return value from generate_script — script text and image search queries."""
    script: str
    image_queries: List[str] = field(default_factory=list)


class ScriptGenerator:
    """Generates narration scripts and image search queries for BrainRot reels."""

    def __init__(self, llm_provider: LLM):
        """
        Args:
            llm_provider: A concrete LLM provider (Groq or Ollama) that
                          fulfills the LLM contract.
        """
        self.llm = llm_provider.get_model()
        print("Initialised ScriptGenerator...")

    def generate_script(
        self,
        topic: str,
        voice: str = "michael",
        min_words: int = 120,
        max_words: int = 250,
        segment_count: int = 3,
    ) -> ScriptResult:
        """Generate a spoken narration script AND image search queries in one LLM call.

        The LLM is instructed to produce a strictly formatted response using
        <SCRIPT>...</SCRIPT> and <QUERIES>...</QUERIES> XML tags.  The parser
        is regex-based and robust to surrounding whitespace and minor
        formatting variations.  Falls back gracefully if parsing fails.

        Args:
            topic:          The subject to explain (e.g. "RAG Chunking Techniques").
            voice:          Character voice key — must exist in CHARACTER_PERSONAS.
            min_words:      Minimum word count for the script.
            max_words:      Maximum word count for the script.
            segment_count:  Number of image queries to generate (matches video segments).

        Returns:
            ScriptResult with .script (str) and .image_queries (List[str]).

        Raises:
            KeyError: If the requested voice is not in CHARACTER_PERSONAS.
        """
        if voice not in CHARACTER_PERSONAS:
            available = ", ".join(CHARACTER_PERSONAS.keys())
            raise KeyError(
                f"Unknown voice '{voice}'. Available voices: {available}"
            )

        persona = CHARACTER_PERSONAS[voice]

        system_msg = SYSTEM_PROMPT_TEMPLATE.format(
            persona=persona,
            min_words=min_words,
            max_words=max_words,
            segment_count=segment_count,
        )

        human_msg = f"Topic: {topic}"

        print(f"Generating script + image queries for '{topic}' in {voice}'s voice...")

        response = self.llm.invoke([
            SystemMessage(content=system_msg),
            HumanMessage(content=human_msg),
        ])

        raw = response.content.strip()
        return self._parse_response(raw, topic, segment_count, min_words)

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        raw: str,
        topic: str,
        segment_count: int,
        min_words: int,
    ) -> ScriptResult:
        """Extract script and queries from the LLM's structured output.

        Strategy (in order of preference):
          1. Both <SCRIPT> and <QUERIES> tags present — ideal path.
          2. Only <SCRIPT> tag — use topic-based fallback queries.
          3. No tags at all — treat entire response as script, use fallback queries.
        """
        script = self._extract_tag(raw, "SCRIPT")
        queries = self._extract_queries(raw, segment_count)

        if not script:
            # No <SCRIPT> tag — treat the whole response as the script
            # (strip any <QUERIES> block first)
            script = re.sub(r'<QUERIES>.*?</QUERIES>', '', raw, flags=re.DOTALL).strip()
            print("  [Parser] <SCRIPT> tag not found — using full response as script.")

        # Strip leading/trailing quotes the LLM sometimes adds
        if script.startswith('"') and script.endswith('"'):
            script = script[1:-1].strip()

        word_count = len(script.split())
        print(f"  Script: {word_count} words")

        if word_count < min_words * 0.5:
            print(
                f"  ⚠️  Warning: Script is very short ({word_count} words, "
                f"target {min_words}+). LLM may have under-generated."
            )

        if not queries:
            print("  [Parser] No valid queries found — generating topic-based fallbacks.")
            queries = self._topic_fallback_queries(topic, segment_count)
        elif len(queries) < segment_count:
            print(f"  [Parser] Only {len(queries)}/{segment_count} queries parsed — padding with fallbacks.")
            fallbacks = self._topic_fallback_queries(topic, segment_count)
            queries.extend(fallbacks[len(queries):])

        print(f"  Image queries: {queries}")
        return ScriptResult(script=script, image_queries=queries)

    @staticmethod
    def _extract_tag(text: str, tag: str) -> str:
        """Extract content from <TAG>...</TAG>, stripping leading/trailing whitespace."""
        match = re.search(
            rf'<{tag}>\s*(.*?)\s*</{tag}>',
            text,
            re.DOTALL | re.IGNORECASE,
        )
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_queries(text: str, expected: int) -> List[str]:
        """Extract Q1/Q2/Q3 lines from inside the <QUERIES> block.

        Looks for lines matching 'Q<n>: <query text>' inside the block.
        Falls back to extracting any such lines from the full response.
        """
        # Try to narrow to the <QUERIES> block first
        block_match = re.search(
            r'<QUERIES>\s*(.*?)\s*</QUERIES>',
            text,
            re.DOTALL | re.IGNORECASE,
        )
        search_area = block_match.group(1) if block_match else text

        # Match lines like: Q1: some query text
        raw_matches = re.findall(
            r'Q\d+\s*:\s*(.+)',
            search_area,
            re.IGNORECASE,
        )

        queries = [q.strip().strip('"').strip("'") for q in raw_matches if q.strip()]
        return queries[:expected]  # Never return more than requested

    @staticmethod
    def _topic_fallback_queries(topic: str, count: int) -> List[str]:
        """Generate basic topic-anchored queries when the LLM parse fails."""
        topic_short = " ".join(topic.strip().split()[:5])
        suffixes = ["explained diagram", "visualization infographic", "concept overview"]
        queries = []
        for i in range(count):
            suffix = suffixes[i % len(suffixes)]
            queries.append(f"{topic_short} {suffix}")
        return queries
