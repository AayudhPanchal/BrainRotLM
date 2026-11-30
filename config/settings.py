from typing import Literal, Optional
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class SettingValidator(BaseSettings):
    '''
    This class is responsible for loading the .env file variables, performing type checking and validation on API keys and more for early failure checking
    '''
    
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')
    
    # --- GENERAL ---
    ENV: Literal["CLOUD", "LOCAL"]
    
    # --- CLOUD PROVIDER ---
    PINECONE_API_KEY: Optional[str] = None
    PINECONE_INDEX_NAME: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL_NAME: str = "openai/gpt-oss-120b"
    GEMINI_API_KEY: Optional[str] = None
    
    # --- LOCAL PROVIDER ---
    CHROMA_PERSIST_DIR: str = "persistent/chromadb"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL_NAME: str = "llama3.2:latest"
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    GEMINI_EMBEDDING_MODEL: str = ''
    
    # --- SERVICES ---
    VIDEO_DIRECTORY: str = "public/media/videos"
    DEFAULT_VIDEO_THEME: str = "minecraft"
    VOICE_SAMPLES_DIRECTORY: str = "public/media/voices"
    VOICE_ORIGINALS_DIRECTORY: str = "public/media/voices/originals"
    DEFAULT_VOICE: Optional[str] = None  # Options: "michael", "jim", "dwight", "pam", "creed"
    
    # --- IMAGE OVERLAY ---
    IMAGE_OVERLAY_ENABLED: bool = True
    IMAGE_CACHE_DIR: str = "public/media/images"
    AVATAR_DIRECTORY: str = "public/media/avatars"
    
    # --- PIPELINE ---
    # Force a script-writing LLM regardless of ENV ("groq" or "ollama"); None = pick by ENV.
    LLM_PROVIDER: Optional[Literal["groq", "ollama"]] = None
    SCRIPT_TEMPERATURE: float = 0.8   # creative writing needs more than the 0.1 RAG default
    TEMP_DIR: str = "temp_files"
    OUTPUT_DIR: str = "outputs"
    DEFAULT_MAX_SCRIPT_WORDS: int = 250
    DEFAULT_MIN_SCRIPT_WORDS: int = 120
    
    # -----------------------------------------------------------------------------
    #                   >>>>>>>>> ESSENTIAL VALIDATION <<<<<<<<<
    # -----------------------------------------------------------------------------
    @property
    def llm_provider(self) -> str:
        """The LLM that will actually be used: LLM_PROVIDER, else CLOUD -> groq, LOCAL -> ollama."""
        return self.LLM_PROVIDER or ("groq" if self.ENV == "CLOUD" else "ollama")

    @model_validator(mode='after')
    def check_required_keys(self):
        # Fail at start-up, not minutes into a render. Pinecone is only needed by the
        # (optional) RAG vector-store provider, which validates its own config on use.
        if self.llm_provider == "groq" and not self.GROQ_API_KEY:
            raise ValueError("The Groq LLM is selected (LLM_PROVIDER/ENV) but GROQ_API_KEY is missing from .env.")
        return self
    
settings = SettingValidator()