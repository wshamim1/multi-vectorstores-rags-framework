"""Pinecone vector store implementation."""
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from .base_store import BaseVectorStore
from utils.logger import get_logger

logger = get_logger(__name__)

class PineconeVectorStore(BaseVectorStore):
    """Pinecone vector store implementation.
    
    Provides cloud-based vector storage using Pinecone.
    """

    def __init__(
        self,
        embedding: Embeddings,
        api_key: str,
        index_name: str = "rag-index",
        namespace: Optional[str] = None,
        create_index: bool = True,
        dimension: int = 1536,
        metric: str = "cosine",
        cloud: str = "aws",
        region: str = "us-east-1"
    ):
        """Initialize Pinecone vector store.
        
        Args:
            embedding: Embedding model instance
            api_key: Pinecone API key
            index_name: Name of the Pinecone index
            namespace: Optional namespace for the index
            create_index: Whether to create index if it doesn't exist
            dimension: Vector dimension (must match embedding model)
            metric: Distance metric (cosine, euclidean, dotproduct)
            cloud: Cloud provider (aws, gcp, azure)
            region: Cloud region
        """
        super().__init__(embedding)
        self.api_key = api_key
        self.index_name = index_name
        self.namespace = namespace
        self.create_index = create_index
        self.dimension = dimension
        self.metric = metric
        self.cloud = cloud
        self.region = region
        self._vectorstore = None
        
        logger.info(
            f"Initialized PineconeVectorStore with index={index_name}, "
            f"namespace={namespace}, create_index={create_index}, "
            f"dimension={dimension}"
        )

    def _create_index_if_needed(self, pc):
        """Create Pinecone index if it doesn't exist and create_index is True.
        
        Args:
            pc: Pinecone client instance
        """
        from pinecone import ServerlessSpec
        
        existing_indexes = pc.list_indexes().names()
        
        if self.index_name not in existing_indexes:
            if self.create_index:
                logger.info(
                    f"Index '{self.index_name}' not found. Creating new index with "
                    f"dimension={self.dimension}, metric={self.metric}"
                )
                
                try:
                    pc.create_index(
                        name=self.index_name,
                        dimension=self.dimension,
                        metric=self.metric,
                        spec=ServerlessSpec(
                            cloud=self.cloud,
                            region=self.region
                        )
                    )
                    logger.info(f"✓ Successfully created index '{self.index_name}'")
                except Exception as e:
                    logger.error(f"Failed to create index: {e}")
                    raise
            else:
                error_msg = (
                    f"Index '{self.index_name}' not found and PINECONE_CREATE_INDEX is false. "
                    f"Please create the index manually or set PINECONE_CREATE_INDEX=true"
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
        else:
            logger.info(f"Using existing index '{self.index_name}'")

    def _get_vectorstore(self):
        """Get or create the Pinecone vectorstore instance."""
        if self._vectorstore is None:
            try:
                from langchain_pinecone import PineconeVectorStore as PineconeVS
                from pinecone import Pinecone
                
                # Initialize Pinecone client
                pc = Pinecone(api_key=self.api_key)
                
                # Create index if needed
                self._create_index_if_needed(pc)
                
                # Get index
                index = pc.Index(self.index_name)
                
                self._vectorstore = PineconeVS(
                    index=index,
                    embedding=self.embedding,
                    namespace=self.namespace
                )
                logger.info("✓ Pinecone vectorstore initialized")
            except ImportError as e:
                logger.error("langchain-pinecone or pinecone-client not installed")
                raise ImportError(
                    "Pinecone packages required. Install with: "
                    "pip install langchain-pinecone pinecone-client"
                ) from e
        
        return self._vectorstore

    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to Pinecone.
        
        Args:
            documents: List of documents to add
        
        Raises:
            Exception: If adding documents fails
        """
        try:
            vectorstore = self._get_vectorstore()
            vectorstore.add_documents(documents)  # type: ignore
            logger.info(f"Added {len(documents)} documents to Pinecone")
        except Exception as e:
            logger.error(f"Error adding documents to Pinecone: {e}")
            raise

    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        **kwargs
    ) -> List[Document]:
        """Search for similar documents in Pinecone.
        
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
            logger.info(f"Retrieved {len(results)} documents from Pinecone")
            return results
        except Exception as e:
            logger.error(f"Error searching Pinecone: {e}")
            raise

