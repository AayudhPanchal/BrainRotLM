from typing import List
from contracts.embedding_contract import Embedding
from contracts.vector_store_contract import VectorStore
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from config.settings import settings
import pinecone

class PineconeProvider(VectorStore):
    
    """
    The concrete implementation of the VectorStore contract for Pinecone.

    This class handles all the specific logic for initializing, populating,
    and querying a Pinecone index in the cloud.
    """
    
    def __init__(self, embedding_model: Embedding):
        super().__init__()
        if not settings.PINECONE_API_KEY or not settings.PINECONE_INDEX_NAME:
            raise ValueError("PINECONE_API_KEY and PINECONE_INDEX_NAME must be set in .env to use Pinecone.")

        pinecone.init(settings.PINECONE_API_KEY)
        self.embedding_object = embedding_model.get_embedding()
        self.idx_name = settings.PINECONE_INDEX_NAME
        
        if self.idx_name not in pinecone.list_indexes():
            print(f"Pinecone index '{self.idx_name}' not found. Creating new index...")
            pinecone.create_index(
                name=self.idx_name,
                dimension=768,
                metric='cosine'
            )
            
        self.vector_store = PineconeVectorStore(
            index_name=self.idx_name,
            embedding=self.embedding_object
        )
        print("Initialised Pinecone vector store...")
        
    def add_documents(self, documents: List[Document]):
        
        """
        Adds a list of documents to the Pinecone index.

        This method uses the underlying Pinecone client's functionality to
        embed and upsert the documents.

        Args:
            documents (List[Document]): A list of Langchain compatible Documents.
        """
        
        print(f"Adding {len(documents)} documents to Pinecone index '{self.index_name}'...")
        self.vector_store.add_documents(documents)
        print("Documents added successfully.")
        
    def retrieve(self):
        
        """
        Returns a LangChain-compatible retriever for the Pinecone index.

        This method MUST match the name of the abstract method in the
        VectorStore contract.

        Returns:
            VectorStoreRetriever: A LangChain-compatible retriever.
        """
        
        return self.vector_store.as_retriever()