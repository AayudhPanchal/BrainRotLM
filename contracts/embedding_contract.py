from abc import ABC, abstractmethod
from langchain_core.embeddings import Embeddings

class Embedding(ABC):
    
    """
    Base class for implementing the embedding model
    """
    
    @abstractmethod
    def get_embedding(self) -> Embeddings:
        """Returns the Langchain compatible embedding object

        Returns:
            Embeddings: An instance of the embedding object in Langchain
        """
        pass