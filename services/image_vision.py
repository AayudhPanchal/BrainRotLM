"""
Visual check of a downloaded picture with CLIP (runs locally, no API).

Titles can lie: a result called "Git branching tutorial" may be a stock photo,
a book cover or a meme. CLIP compares the picture itself against the card's
concept and a set of "not an explanatory figure" descriptions, zero-shot:

    p(concept) = softmax over [concept prompt, distractor prompts]

A picture is accepted when the concept wins enough of the probability mass.
Calibrated on real downloads: diagrams score ~1.0, photos/avatars/gameplay
~0.0. CLIP can't read diagram text, so it does NOT tell one diagram from
another (every diagram scores high for every topic): concept-level
correctness stays with the title judge (services.image_judge). This check
catches title-lies: photos, book covers, memes, ads, logos.

The model is loaded from the local Hugging Face cache only; if it isn't there
the check is disabled (and logged) rather than downloading at render time.
"""

import logging
from typing import List, Optional

log = logging.getLogger(__name__)

MODEL_ID = "openai/clip-vit-base-patch32"
MIN_CONCEPT_PROBABILITY = 0.35

DISTRACTORS = [
    "a photo of a person",
    "a photo of people at work in an office",
    "a book cover",
    "a meme with text",
    "a product photo",
    "an advertisement banner",
    "a landscape photo",
    "a cartoon character",
    "a logo",
]


class ImageVerifier:

    def __init__(self, device: Optional[str] = None):
        self._model = None
        self._processor = None
        self._device = device
        self.available = True

    def _load(self) -> bool:
        if self._model is not None or not self.available:
            return self.available
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import CLIPModel, CLIPProcessor
            path = snapshot_download(MODEL_ID, local_files_only=True)
            self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = CLIPModel.from_pretrained(path).to(self._device).eval()
            self._processor = CLIPProcessor.from_pretrained(path)
            log.info(f"Loaded CLIP image verifier on {self._device}")
        except Exception as e:
            log.warning(f"Visual image check disabled ({type(e).__name__}: {e})")
            self.available = False
        return self.available

    def concept_probability(self, image_path: str, concept: str) -> Optional[float]:
        """Probability CLIP assigns to 'a diagram of <concept>' against the distractors."""
        if not self._load():
            return None
        import torch
        from PIL import Image
        prompts: List[str] = [f"a technical diagram or chart explaining {concept}"] + DISTRACTORS
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        inputs = self._processor(text=prompts, images=image, return_tensors="pt", padding=True).to(self._device)
        with torch.no_grad():
            logits = self._model(**inputs).logits_per_image[0]
        return float(torch.softmax(logits, dim=0)[0])

    def text_similarity(self, image, description: str) -> Optional[float]:
        """How well a PIL image matches a text description (CLIP logit; higher = closer)."""
        if not self._load():
            return None
        import torch
        inputs = self._processor(text=[description], images=image.convert("RGB"), return_tensors="pt",
                                 padding=True, truncation=True).to(self._device)
        with torch.no_grad():
            return float(self._model(**inputs).logits_per_image[0, 0])

    def accepts(self, image_path: str, concept: str) -> bool:
        p = self.concept_probability(image_path, concept)
        if p is None:
            return True   # check unavailable: rely on ranking + title judge
        if p < MIN_CONCEPT_PROBABILITY:
            log.info(f"Rejected picture for '{concept}': looks like something else (p={p:.2f})")
            return False
        return True
