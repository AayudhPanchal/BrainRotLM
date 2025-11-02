from contracts.embedding_contract import Embedding
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import Embeddings
from config.settings import settings

class GeminiEmbeddingProvider(Embedding):
    
    """
    Defines the Gemini embedding model, initialises it and returns it for Langchain to use
    """
    
    def __init__(self):
        super().__init__()
        self.embedding_model = GoogleGenerativeAIEmbeddings(
            model=settings.GEMINI_EMBEDDING_MODEL,
            google_api_key=settings.GEMINI_API_KEY
        )
        print(f"Gemini embedding model: {settings.GEMINI_EMBEDDING_MODEL} initialised.")
        
    def get_embedding(self):
        
        """
        Gets the Langchain compatible embedding object
        """
        
        return self.embedding_model