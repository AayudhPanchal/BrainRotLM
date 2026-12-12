"""
Which parts of each character's recording (public/media/voices/originals/<key>.wav) are its cloning reference.

Chosen by the owner by ear, from candidates cut at whole sentences (2026-12-12). Each span is (start, end)
in seconds; services/voice_prep.py moves its edges to the nearest whole words (the end to a sentence end
when one is close), so the reference never starts or stops mid-word and its transcript is exactly what is
said. Several spans are joined, with a short pause between them, into one reference. The spans also say
whose voice the character is: segments elsewhere in the recording that sound like them set the voice
check's average and threshold.

A character without spans gets its reference chosen automatically (the clearest clips of the voice heard
most in the recording).
"""

from typing import Dict, List, Tuple

REFERENCE_SPANS: Dict[str, List[Tuple[float, float]]] = {
    "michael": [(434.6, 452.5)],                    # "what is it like being single? ... the quickest results." (no "Yeah")
    "dwight": [(16.6, 43.5)],                       # "In the morning, the cops come ... I go to Berlin."
    "creed": [(590.0, 609.5)],                      # "I've been caught several times ... a sock filled with nickels"
    "jim": [(65.4, 90.2), (225.5, 235.1)],          # Secret Santa teapot, then "Big Tuna"
}
SPAN_END_SLACK = 3.0            # the end may move this far to finish a sentence
