"""
Pictures for image cards, drawn by a local diffusion model (no internet, no API).

The script asks for an *illustration* of an idea ("a librarian robot predicting the next word of
a sentence"): diffusion models cannot draw accurate labelled diagrams, so exact structure is
left to the drawn flow / layers / code cards. Every prompt gets the same house style, so the
pictures in a reel look related. Several candidates are painted for each, and CLIP keeps the closest.

SDXL-Turbo does not fit on a 6 GB GPU in one piece, so its parts take turns: the text encoders turn
every description into numbers and leave, then the painter loads. Nothing is parked in RAM.
"""

import gc
import hashlib
import logging
import os
from typing import Dict, List, Optional

from config.settings import settings

log = logging.getLogger(__name__)

HOUSE_STYLE = ("flat vector illustration, clean bold shapes, vibrant colours, soft shading, "
               "simple background, editorial explainer art, high detail")
WIDTH, HEIGHT = 896, 576      # the shape of a card's picture area, so no white bars beside it
STEPS = 4
CANDIDATES = 4          # pictures painted per card; the one closest to the description (CLIP) is kept


class ImageGenerator:

    def __init__(self, cache_dir: str, vision=None):
        self.cache_dir = os.path.join(cache_dir, "generated")
        self.vision = vision        # optional CLIP checker used to pick the best candidate

    def picture(self, description: str) -> Optional[str]:
        """Path of a PNG illustrating `description` (cached by prompt), or None."""
        return self.pictures([description]).get(description)

    def pictures(self, descriptions: List[str]) -> Dict[str, str]:
        """The path of each description's picture, painting whichever are not cached yet."""
        os.makedirs(self.cache_dir, exist_ok=True)
        paths = {description: self._path(description) for description in dict.fromkeys(descriptions)}
        missing = [description for description, path in paths.items() if not os.path.isfile(path)]
        if missing:
            try:
                for description, candidates in self._paint(missing):
                    self._most_relevant(candidates, description).save(paths[description])
            except Exception as e:     # a missing model or out-of-memory must not stop the reel
                log.warning(f"[ImageGen] could not paint: {type(e).__name__}: {e}")
            finally:
                _free_gpu()
        return {description: path for description, path in paths.items() if os.path.isfile(path)}

    def _path(self, description: str) -> str:
        identity = f"{settings.IMAGE_MODEL}|{description}|{HOUSE_STYLE}|{WIDTH}x{HEIGHT}|{CANDIDATES}"
        return os.path.join(self.cache_dir, f"{hashlib.sha1(identity.encode()).hexdigest()[:16]}.png")

    # ------------------------------------------------------------------

    def _paint(self, descriptions: List[str]):
        """Yield (description, candidate pictures)."""
        encoded = self._encode(descriptions)
        _free_gpu()
        painter = self._load_painter()
        import torch

        for description, (embeds, pooled) in zip(descriptions, encoded):
            seed = int(hashlib.sha1(description.encode()).hexdigest()[:8], 16)
            candidates = []
            for k in range(CANDIDATES):     # one at a time: a batch would not fit
                candidates += painter(
                    prompt_embeds=embeds.to("cuda"), pooled_prompt_embeds=pooled.to("cuda"), num_inference_steps=STEPS,
                    guidance_scale=0.0, width=WIDTH, height=HEIGHT,
                    generator=torch.Generator("cpu").manual_seed(seed + k)).images
            log.info(f"[ImageGen] painted {CANDIDATES} candidates of '{description}'")
            yield description, candidates

    @staticmethod
    def _encode(descriptions: List[str]):
        """Each description as the numbers the painter reads, kept in RAM (they are tiny)."""
        import torch
        from diffusers import StableDiffusionXLPipeline

        encoder = StableDiffusionXLPipeline.from_pretrained(_model_path(), torch_dtype=torch.float16, variant="fp16",
                                                            unet=None, vae=None).to("cuda")
        with torch.no_grad():
            outputs = [encoder.encode_prompt(f"{description}, {HOUSE_STYLE}", device="cuda",
                                             num_images_per_prompt=1, do_classifier_free_guidance=False)
                       for description in descriptions]
        return [(embeds.cpu(), pooled.cpu()) for embeds, _, pooled, _ in outputs]

    @staticmethod
    def _load_painter():
        import torch
        from diffusers import StableDiffusionXLPipeline

        log.info(f"[ImageGen] loading {settings.IMAGE_MODEL}")
        painter = StableDiffusionXLPipeline.from_pretrained(
            _model_path(), torch_dtype=torch.float16, variant="fp16", text_encoder=None, text_encoder_2=None,
            tokenizer=None, tokenizer_2=None).to("cuda")
        painter.enable_vae_tiling()
        painter.set_progress_bar_config(disable=True)
        return painter

    def _most_relevant(self, candidates, description: str):
        if self.vision is None or len(candidates) == 1:
            return candidates[0]
        scores = [self.vision.text_similarity(image, description) for image in candidates]
        if any(score is None for score in scores):
            return candidates[0]
        best = scores.index(max(scores))
        log.info(f"[CLIP] kept candidate {best + 1} of {len(candidates)}: " + ", ".join(f"{score:.1f}" for score in scores))
        return candidates[best]


def _model_path() -> str:
    from services.qwen_tts_generator import _resolve_model_path
    return _resolve_model_path(settings.IMAGE_MODEL)


def _free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
