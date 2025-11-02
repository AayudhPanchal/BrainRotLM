from abc import ABC, abstractmethod
from langchain_core.language_models import BaseLanguageModel

class LLM(ABC):
    '''
    Abstract class for an LLM to use in RAG with Langchain
    '''
    
    @abstractmethod
    def get_model(self) -> BaseLanguageModel:
        """Returns an LLM object for Langchain to use

        This is the sole method in the contract. It delegates the complex tasks
        of invoking, streaming, and batching to the returned LangChain object,
        adhering to the principle of "delegation over re-implementation."
    
        Returns:
            BaseLanguageModel: An initialized instance of a class that inherits from LangChain's
            BaseLanguageModel, ready to be used.
        """