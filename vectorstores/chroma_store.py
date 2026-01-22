"""ChromaDB vector store implementation."""
from typing import List, Optional
from pathlib import Path
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from .base_store import BaseVectorStore
from utils.logger import get_logger

logger = get_logger(__name__)

class ChromaVectorStore(BaseVectorStore):
    """ChromaDB vector store implementation.
    
    Provides persistent vector storage using ChromaDB with
    automatic persistence to disk.
    """

    def __init__(
        self, 
        embedding: Embeddings,
        persist_directory: str = "./local-dbs/chroma_data",
        collection_name: str = "rag_collection"
    ):
        """Initialize Chroma vector store.
        
        Args:
            embedding: Embedding model instance
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
        """
        super().__init__(embedding)
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self._vectorstore = None
        
        # Create persist directory if it doesn't exist
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        
        logger.info(
            f"Initialized ChromaVectorStore with persist_dir={persist_directory}, "
            f"collection={collection_name}"
        )

    def _get_vectorstore(self):
        """Get or create the Chroma vectorstore instance."""
        if self._vectorstore is None:
            try:
                from langchain_chroma import Chroma
                
                self._vectorstore = Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self.embedding,
                    persist_directory=self.persist_directory
                )
                logger.info("ChromaDB vectorstore initialized")
            except ImportError as e:
                logger.error("langchain-chroma not installed")
                raise ImportError(
                    "langchain-chroma is required. Install with: pip install langchain-chroma"
                ) from e
        
        return self._vectorstore

    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to Chroma.
        
        Args:
            documents: List of documents to add
        
        Raises:
            Exception: If adding documents fails
        """
        try:
            vectorstore = self._get_vectorstore()
            vectorstore.add_documents(documents)  # type: ignore
            logger.info(f"Added {len(documents)} documents to ChromaDB")
        except Exception as e:
            logger.error(f"Error adding documents to ChromaDB: {e}")
            raise

    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        **kwargs
    ) -> List[Document]:
        """Search for similar documents in Chroma.
        
        Args:
            query: Query text
            k: Number of documents to return
            **kwargs: Additional search parameters
        
        Returns:
            List of similar documents
        
        Raises:
            Exception: If search fails
        """
        try:
            vectorstore = self._get_vectorstore()
            results = vectorstore.similarity_search(query, k=k, **kwargs)  # type: ignore
            logger.info(f"Retrieved {len(results)} documents from ChromaDB")
            return results
        except Exception as e:
            logger.error(f"Error searching ChromaDB: {e}")
            raise