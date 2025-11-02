from abc import ABC, abstractmethod
from typing import List
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

class VectorStore(ABC):
    '''
    Abstract class for a Vector Store to use with Langchain
    '''
    
    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        '''
        Adds a list of passed documents into the Vector Database.
        
        Args:
            documents: A list of documents to be added to the Vector Store
        '''
        pass
    
    @abstractmethod
    def retrieve(self) -> VectorStoreRetriever:
        '''
        Provides a Langchain Retriever object, that can fetch documents relevant to the user query using similarity search methods
        
        Returns:
            VectorStoreRetriever object
        '''
        pass