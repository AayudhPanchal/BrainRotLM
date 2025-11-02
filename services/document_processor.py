from langchain_community.document_loaders import PyPDFLoader, UnstructuredPowerPointLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List

class DocumentProcessor:
    
    """
    This is the document processor class that ingests files such as PDFs and PPTXs and converts them into a list of documents that will be passed to the vector store for storage.
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 250):
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap
        )
        print("Initialised Document Processor...")
        
    def process_document(self, file_path: str, file_type: str) -> List[Document]:
        if file_type == 'pdf':
            loader = PyPDFLoader(file_path)
        elif file_type == 'pptx':
            loader = UnstructuredPowerPointLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    
        raw_docs = loader.load()
        chunked_docs = self.text_splitter.split_documents(raw_docs)
        print(f"Processed {file_path} into {len(chunked_docs)} chunks.")
        return chunked_docs