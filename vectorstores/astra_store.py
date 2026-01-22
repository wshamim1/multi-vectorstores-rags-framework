"""Astra DB (DataStax) vector store implementation."""
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from .base_store import BaseVectorStore
from utils.logger import get_logger

logger = get_logger(__name__)

class AstraVectorStore(BaseVectorStore):
    """Astra DB vector store implementation.
    
    Provides cloud-based vector storage using DataStax Astra DB.
    """

    def __init__(
        self, 
        embedding: Embeddings,
        token: str,
        api_endpoint: str,
        collection_name: str = "rag_collection",
        namespace: Optional[str] = None
    ):
        """Initialize Astra DB vector store.
        
        Args:
            embedding: Embedding model instance
            token: Astra DB application token
            api_endpoint: Astra DB API endpoint URL
            collection_name: Name of the collection
            namespace: Optional namespace (keyspace)
        """
        super().__init__(embedding)
        self.token = token
        self.api_endpoint = api_endpoint
        self.collection_name = collection_name
        self.namespace = namespace
        self._vectorstore = None
        
        logger.info(
            f"Initialized AstraVectorStore with collection={collection_name}, "
            f"namespace={namespace}"
        )

    def _get_vectorstore(self):
        """Get or create the Astra DB vectorstore instance."""
        if self._vectorstore is None:
            try:
                from langchain_astradb import AstraDBVectorStore
                
                logger.info("Connecting to Astra DB...")
                
                self._vectorstore = AstraDBVectorStore(
                    collection_name=self.collection_name,
                    embedding=self.embedding,
                    token=self.token,
                    api_endpoint=self.api_endpoint,
                    namespace=self.namespace
                )
                
                logger.info("✓ Astra DB vectorstore initialized")
            except ImportError as e:
                logger.error("langchain-astradb not installed")
                raise ImportError(
                    "Astra DB package required. Install with: "
                    "pip install langchain-astradb"
                ) from e
            except Exception as e:
                logger.error(f"Failed to connect to Astra DB: {e}")
                raise
        
        return self._vectorstore

    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to Astra DB.
        
        Args:
            documents: List of documents to add
        
        Raises:
            Exception: If adding documents fails
        """
        try:
            vectorstore = self._get_vectorstore()
            vectorstore.add_documents(documents)  # type: ignore
            logger.info(f"✓ Added {len(documents)} documents to Astra DB")
        except Exception as e:
            logger.error(f"Error adding documents to Astra DB: {e}")
            raise

    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        **kwargs
    ) -> List[Document]:
        """Search for similar documents in Astra DB.
        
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
            logger.info(f"✓ Retrieved {len(results)} documents from Astra DB")
            return results
        except Exception as e:
            logger.error(f"Error searching Astra DB: {e}")
            raise

