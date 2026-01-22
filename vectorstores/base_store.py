"""Base vector store interface."""
from abc import ABC, abstractmethod
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

class BaseVectorStore(ABC):
    """Abstract base class for vector stores.
    
    All vector store implementations must inherit from this class
    and implement the required methods.
    """

    def __init__(self, embedding: Embeddings):
        """Initialize vector store with embedding model.
        
        Args:
            embedding: Embedding model instance
        """
        self.embedding = embedding

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector store.
        
        Args:
            documents: List of documents to add
        
        Raises:
            Exception: If adding documents fails
        """
        pass

    @abstractmethod
    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        **kwargs
    ) -> List[Document]:
        """Search for similar documents.
        
        Args:
            query: Query text
            k: Number of documents to return
            **kwargs: Additional search parameters
        
        Returns:
            List of similar documents
        
        Raises:
            Exception: If search fails
        """
        pass

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """Retrieve documents (alias for similarity_search).
        
        Args:
            query: Query text
            k: Number of documents to return
        
        Returns:
            List of similar documents
        """
        return self.similarity_search(query, k=k)