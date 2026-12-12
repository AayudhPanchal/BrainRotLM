"""
Which part of each character's recording (public/media/voices/originals/<key>.wav) is its cloning reference.

Chosen by the owner, who knows where each recording is the character alone and at their best. A span
is (start, end) in seconds; services/voice_prep.py moves its edges to the nearest whole words (the end
to a sentence end when one is close), so the reference never starts or stops mid-word and its
transcript is exactly what is said. The span also says whose voice the character is: segments
elsewhere in the recording that sound like it set the voice check's average and threshold.

A character without a span gets its reference chosen automatically (the clearest clips of the
voice heard most in the recording).
"""

from typing import Dict, Tuple

REFERENCE_SPANS: Dict[str, Tuple[float, float]] = {
    "jim": (0.0, 24.0),         # "the first 24 seconds"
    "dwight": (0.0, 30.0),      # "the whole clip, or however much is required": ~30 s keeps each take fast
    "creed": (33.0, 45.0),
    "michael": (0.0, 30.0),     # "the first 30ish seconds"
}
SPAN_END_SLACK = 3.0            # the end may move this far to finish a sentence ("30ish")
