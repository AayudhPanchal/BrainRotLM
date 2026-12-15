"""Settings from .env. Everything runs locally by default; LLM_PROVIDER=groq writes scripts in the cloud instead."""

from typing import Literal, Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SettingValidator(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM ---
    LLM_PROVIDER: Literal["ollama", "groq"] = "ollama"     # ollama = local, groq = cloud
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL_NAME: str = "openai/gpt-oss-120b"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL_NAME: str = "qwen3:14b"
    OLLAMA_CONTEXT_TOKENS: int = 12288     # the longest call: a review (short prompt + 8192 reply tokens)
    OLLAMA_MAX_REPLY_TOKENS: int = 4096
    OLLAMA_KEEP_ALIVE: str = "10m"
    # Sampling the local model uses besides the temperature. None = the model's own (its Modelfile):
    # qwen3:14b, imported with config/ollama/qwen3.Modelfile, has top_p 0.8, top_k 20, repeat_penalty 1.05;
    # qwen3:8b from Ollama's library has top_p 0.95, top_k 20, repeat_penalty 1.
    OLLAMA_TOP_P: Optional[float] = None
    OLLAMA_TOP_K: Optional[int] = None
    OLLAMA_REPEAT_PENALTY: Optional[float] = None

    # --- Script writing (each value is an ablation's subject: docs/ABLATIONS.md) ---
    SCRIPT_TEMPERATURE: float = 0.8        # the writer
    REVIEW_TEMPERATURE: float = 0.2        # the reviewers, which think before answering
    WRITER_THINKING: bool = False          # whether the writer thinks before answering too
    THINKING_REPLY_TOKENS: int = 8192      # room for a thinking call's reasoning plus its answer
    WORDS_PER_LINE: int = 13               # sets how many lines fill a reel of a given length
    # "writers_room": Researcher -> Outliner -> Writer -> Critic/Editor (core/writers_room)
    # "small_room":   Planner -> Writer -> Fact checker (core/writers_room/small_room.py); ablation A6 compares it
    #                 with the writers' room
    # "classic":      one writer drafts and revises, then fact check, punch-up and read-aloud passes
    #                 (core/dialogue_writer.py); lost ablation A1, to be removed
    SCRIPT_WRITER: Literal["writers_room", "small_room", "classic"] = "writers_room"

    # --- Pictures on cards ---
    # "generate": a local diffusion model draws each picture (fully offline)
    # "search":   web image search, ranked and checked (needs internet)
    IMAGE_SOURCE: str = "generate"
    IMAGE_MODEL: str = "stabilityai/sdxl-turbo"

    # --- Voices ---
    # "original": clone each character from the recordings in ORIGINALS_DIR (prepared into PRIVATE_REFS_DIR);
    #             a character without usable recordings, or a line no take of which passes, uses the designed voice
    # "designed": every character speaks in the voice designed from its description
    VOICE_SOURCE: Literal["original", "designed"] = "original"
    ORIGINALS_DIR: str = "public/media/voices/originals"
    PRIVATE_REFS_DIR: str = "private_refs"

    # --- Files ---
    IMAGE_CACHE_DIR: str = "public/media/images"
    TEMP_DIR: str = "temp_files"
    OUTPUT_DIR: str = "outputs"

    @property
    def llm_model(self) -> str:
        return self.GROQ_MODEL_NAME if self.LLM_PROVIDER == "groq" else self.OLLAMA_MODEL_NAME

    @model_validator(mode="after")
    def _cloud_needs_a_key(self):
        if self.LLM_PROVIDER == "groq" and not self.GROQ_API_KEY:
            raise ValueError("LLM_PROVIDER=groq needs GROQ_API_KEY in .env")
        return self


settings = SettingValidator()
