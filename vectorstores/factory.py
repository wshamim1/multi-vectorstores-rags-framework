"""Factory for creating vector store instances."""
from typing import Optional
from langchain_core.embeddings import Embeddings
from config import VectorStoreConfig
from .base_store import BaseVectorStore
from .chroma_store import ChromaVectorStore
from .pinecone_store import PineconeVectorStore
from utils.logger import get_logger

logger = get_logger(__name__)

def create_vector_store(
    config: VectorStoreConfig,
    embedding: Embeddings
) -> BaseVectorStore:
    """Create a vector store instance based on configuration.
    
    Args:
        config: Vector store configuration
        embedding: Embedding model instance
    
    Returns:
        Vector store instance
    
    Raises:
        ValueError: If provider is not supported
        ImportError: If required package is not installed
    """
    provider = config.provider.lower()
    
    logger.info(f"Creating vector store: {provider}")
    
    if provider == "chroma":
        return ChromaVectorStore(
            embedding=embedding,
            persist_directory=config.chroma_persist_dir,
            collection_name="rag_collection"
        )
    
    elif provider == "pinecone":
        if not config.pinecone_api_key:
            raise ValueError("Pinecone API key is required")
        
        return PineconeVectorStore(
            embedding=embedding,
            api_key=config.pinecone_api_key,
            index_name=config.pinecone_index_name,
            create_index=config.pinecone_create_index,
            dimension=config.pinecone_dimension,
            metric=config.pinecone_metric,
            cloud=config.pinecone_cloud,
            region=config.pinecone_region
        )
    
    elif provider == "milvus":
        try:
            from .milvus_store import MilvusVectorStore
            
            connection_args = {
                "host": config.milvus_host,
                "port": config.milvus_port
            }
            
            return MilvusVectorStore(
                embedding=embedding,
                connection_args=connection_args,
                collection_name=config.milvus_collection_name
            )
        except ImportError as e:
            logger.error("Milvus store not available")
            raise ImportError(
                "Milvus support requires additional packages. "
                "Install with: pip install pymilvus"
            ) from e
    
    elif provider == "elasticsearch":
        try:
            from .elastic_store import ElasticVectorStore
            
            return ElasticVectorStore(
                embedding=embedding,
                elasticsearch_url=config.elasticsearch_url,
                index_name=config.elasticsearch_index_name
            )
        except ImportError as e:
            logger.error("Elasticsearch store not available")
            raise ImportError(
                "Elasticsearch support requires additional packages. "
                "Install with: pip install langchain-elasticsearch elasticsearch"
            ) from e
    
    elif provider == "mongodb":
        try:
            from .mongo_store import MongoDBVectorStore
            
            if not config.mongodb_connection_string:
                raise ValueError("MongoDB connection string is required")
            
            return MongoDBVectorStore(
                embedding=embedding,
                connection_string=config.mongodb_connection_string,
                database_name=config.mongodb_database,
                collection_name=config.mongodb_collection,
                index_name=config.mongodb_index_name
            )
        except ImportError as e:
            logger.error("MongoDB store not available")
            raise ImportError(
                "MongoDB support requires additional packages. "
                "Install with: pip install pymongo"
            ) from e
    
    elif provider == "astra":
        try:
            from .astra_store import AstraVectorStore
            
            if not config.astra_token:
                raise ValueError("Astra DB token is required")
            if not config.astra_api_endpoint:
                raise ValueError("Astra DB API endpoint is required")
            
            return AstraVectorStore(
                embedding=embedding,
                token=config.astra_token,
                api_endpoint=config.astra_api_endpoint,
                collection_name=config.astra_collection_name,
                namespace=config.astra_namespace
            )
        except ImportError as e:
            logger.error("Astra DB store not available")
            raise ImportError(
                "Astra DB support requires additional packages. "
                "Install with: pip install langchain-astradb"
            ) from e
    
    else:
        raise ValueError(f"Unsupported vector store provider: {provider}")

