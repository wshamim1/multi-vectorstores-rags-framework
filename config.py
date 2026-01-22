"""Configuration management for RAG system."""
import os
from dataclasses import dataclass
from typing import Optional, Literal
from dotenv import load_dotenv

load_dotenv()

@dataclass
class EmbeddingConfig:
    """Configuration for embedding models."""
    provider: Literal["openai", "ollama"] = "openai"
    model: str = "text-embedding-3-large"
    base_url: Optional[str] = None  # For Ollama
    api_key: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> "EmbeddingConfig":
        """Create config from environment variables."""
        provider = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
        
        if provider == "openai":
            return cls(
                provider="openai",
                model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"),
                api_key=os.getenv("OPENAI_API_KEY")
            )
        elif provider == "ollama":
            return cls(
                provider="ollama",
                model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            )
        else:
            raise ValueError(f"Unsupported embedding provider: {provider}")

@dataclass
class VectorStoreConfig:
    """Configuration for vector stores."""
    provider: Literal["chroma", "pinecone", "milvus", "elasticsearch", "mongodb", "astra"] = "chroma"
    
    # Chroma
    chroma_persist_dir: str = "./local-dbs/chroma_data"
    
    # Pinecone
    pinecone_api_key: Optional[str] = None
    pinecone_index_name: str = "rag-index"
    pinecone_create_index: bool = True
    pinecone_dimension: int = 1536
    pinecone_metric: str = "cosine"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    
    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection_name: str = "rag_collection"
    
    # Elasticsearch
    elasticsearch_url: str = "http://localhost:9200"
    elasticsearch_index_name: str = "rag_index"
    elasticsearch_ssl_verify: bool = False
    
    # MongoDB
    mongodb_connection_string: Optional[str] = None
    mongodb_database: str = "rag_db"
    mongodb_collection: str = "rag_collection"
    mongodb_index_name: str = "vector_index"
    
    # Astra DB
    astra_token: Optional[str] = None
    astra_api_endpoint: Optional[str] = None
    astra_collection_name: str = "rag_collection"
    astra_namespace: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> "VectorStoreConfig":
        """Create config from environment variables."""
        provider_str = os.getenv("VECTOR_STORE_PROVIDER", "chroma").lower()
        
        # Validate provider
        valid_providers = ["chroma", "pinecone", "milvus", "elasticsearch", "mongodb", "astra"]
        if provider_str not in valid_providers:
            raise ValueError(f"Invalid vector store provider: {provider_str}")
        
        provider = provider_str  # type: ignore
        
        return cls(
            provider=provider,  # type: ignore
            chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./local-dbs/chroma_data"),
            pinecone_api_key=os.getenv("PINECONE_API_KEY"),
            pinecone_index_name=os.getenv("PINECONE_INDEX_NAME", "rag-index"),
            pinecone_create_index=os.getenv("PINECONE_CREATE_INDEX", "true").lower() == "true",
            pinecone_dimension=int(os.getenv("PINECONE_DIMENSION", "1536")),
            pinecone_metric=os.getenv("PINECONE_METRIC", "cosine"),
            pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
            pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
            milvus_host=os.getenv("MILVUS_HOST", "localhost"),
            milvus_port=int(os.getenv("MILVUS_PORT", "19530")),
            milvus_collection_name=os.getenv("MILVUS_COLLECTION_NAME", "rag_collection"),
            elasticsearch_url=os.getenv("ELASTICSEARCH_URL", "http://localhost:9200"),
            elasticsearch_index_name=os.getenv("ELASTICSEARCH_INDEX_NAME", "rag_index"),
            mongodb_connection_string=os.getenv("MONGODB_CONNECTION_STRING"),
            mongodb_database=os.getenv("MONGODB_DATABASE", "rag_db"),
            mongodb_collection=os.getenv("MONGODB_COLLECTION", "rag_collection"),
            mongodb_index_name=os.getenv("MONGODB_INDEX_NAME", "vector_index"),
            astra_token=os.getenv("ASTRA_DB_TOKEN"),
            astra_api_endpoint=os.getenv("ASTRA_DB_API_ENDPOINT"),
            astra_collection_name=os.getenv("ASTRA_DB_COLLECTION_NAME", "rag_collection"),
            astra_namespace=os.getenv("ASTRA_DB_NAMESPACE"),
        )

@dataclass
class LoaderConfig:
    """Configuration for document loaders."""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    @classmethod
    def from_env(cls) -> "LoaderConfig":
        """Create config from environment variables."""
        return cls(
            chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200"))
        )

@dataclass
class AppConfig:
    """Main application configuration."""
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    loader: LoaderConfig
    
    @classmethod
    def from_env(cls) -> "AppConfig":
        """Create complete config from environment variables."""
        return cls(
            embedding=EmbeddingConfig.from_env(),
            vector_store=VectorStoreConfig.from_env(),
            loader=LoaderConfig.from_env()
        )

