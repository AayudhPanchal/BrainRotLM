from contracts.llm_contract import LLM

from langchain_community.chat_models import ChatOllama
from langchain_core.language_models import BaseLanguageModel

from config.settings import settings

class OllamaLLMProvider(LLM):
    
    """
    Concrete implementation of the LLM abstract class for the Ollama model
    """
    
    def __init__(self, temperature: float = 0.1):
        """
        Initializes the ChatOllama model.
        It reads the base URL and model name from the global settings
        to configure the connection.
        """
        
        base_url = settings.OLLAMA_BASE_URL
        model_name = settings.OLLAMA_MODEL_NAME
        
        self.model = ChatOllama(
            base_url=base_url,
            model=model_name,
            temperature=temperature,
        )
        
        print(f"Ollama LLM {model_name} initialised and running on {base_url}...")
        
    def get_model(self) -> BaseLanguageModel:
        """
        Provides the underlying LangChain-compatible language model object.
        This fulfills the contract from the LLM base class.

        Returns:
            An initialized instance of ChatOllama.
        """
        return self.model