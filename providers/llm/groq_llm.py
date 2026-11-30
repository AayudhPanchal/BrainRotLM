import logging
from contracts.llm_contract import LLM

from langchain_groq import ChatGroq
from langchain_core.language_models import BaseLanguageModel

from config.settings import settings

log = logging.getLogger(__name__)

class GroqLLMProvider(LLM):
    
    """
    Concrete implementation for the Groq LLM Provider (Cloud).
    
    This class fulfills the LLM contract by providing a LangChain-compatible
    ChatGroq model configured via the global settings.
    """
    
    def __init__(self, temperature: float = 0.1):
        """
        Initializes the ChatGroq model.
        It reads the API key and (optionally) a model name from the global settings
        to configure the connection.
        """
        api_key = settings.GROQ_API_KEY
        model_name = settings.GROQ_MODEL_NAME 

        extra = {}
        if "gpt-oss" in model_name:
            # Reasoning model: keep thinking short so the answer isn't cut off,
            # and leave plenty of room for a full script.
            extra = {"reasoning_effort": "low", "max_tokens": 8000}

        self.model = ChatGroq(
            groq_api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            **extra,
        )
        
        log.info(f"Initialized Groq LLM Provider with model: {model_name}")
    
    def get_model(self) -> BaseLanguageModel:
        """
        Provides the underlying LangChain-compatible language model object.
        This fulfills the contract from the LLM base class.

        Returns:
            An initialized instance of ChatGroq.
        """
        return self.model
