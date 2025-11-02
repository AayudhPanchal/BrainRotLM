from contracts.embedding_contract import Embedding
from langchain_community.embeddings import HuggingFaceEmbeddings
from config.settings import settings

class HuggingFaceEmbeddingProvider(Embedding):
    
    """
    Defines the implementation of the HuggingFace Embedding Provider
    """
    
    def __init__(self):
        super().__init__()
        self.model_name = settings.EMBEDDING_MODEL
        self.embedding_model = HuggingFaceEmbeddings(
            model=self.model_name,
            model_kwargs={'device': 'cuda'},
            encode_kwargs={'normalize_embeddings': True}
        )
    
    def get_embedding(self):
        
        """
        Gets the Langchain compatible embedding object
        """
        
        return self.embedding_model