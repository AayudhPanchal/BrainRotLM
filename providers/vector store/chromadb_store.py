from contracts.vector_store_contract import VectorStore
from contracts.embedding_contract import Embedding
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from typing import List

class ChromaProvider(VectorStore):
    
    """
    Concrete implementation of the ChromaDB vector store class that will be used for storing and retrieving data
    """

    def __init__(self, persistent_dir: str, embedding_model: Embedding) -> None:
        super().__init__()
        """
            Sets up the chromadb vector store object

            Args:
                persistent_dir (str): The path at which the persistent data has to be stored
                embedding_model (Embedding): The Embedding model that is to be used to generate embeddings
        """
        
        # NOTE: Because the Chroma constructor needs the embedding, so get_embedding() is used from the contract, assuming that the real Embedding object being passed at run time will have the implementation of the get_embedding() method and will be able to provide a real embedding object usable by Langchain 
        embedding_object = embedding_model.get_embedding()
        
        self.vector_store = Chroma(
            collection_name="trial_collection_name",
            embedding_function=embedding_object,
            persist_directory=persistent_dir
        )
        print("Initialised Persistent vector store...")
        
    def add_documents(self, documents: List[Document]) -> None:
        """
            Adds a list of documents to the vector store

            Args:
                documents (List[Document]): A list of Langchain compatible Documents  
        """
        
        self.vector_store.add_documents(documents=documents)
        print("Documents successfully added to vector store.")
        
    def retrieve(self) -> VectorStoreRetriever:
        """
        Returns a LangChain-compatible retriever for the ChromaDB store.

        Returns:
            VectorStoreRetriever: A LangChain-compatible retriever  
        """
        
        return self.vector_store.as_retriever()