"""Embedding model factory for OpenAI and Ollama."""
from typing import Union
from langchain_core.embeddings import Embeddings
from config import EmbeddingConfig
from utils.logger import get_logger

logger = get_logger(__name__)

def get_embedding_model(config: EmbeddingConfig) -> Embeddings:
    """Get embedding model based on configuration.
    
    Args:
        config: Embedding configuration
    
    Returns:
        Embeddings instance (OpenAI or Ollama)
    
    Raises:
        ValueError: If provider is not supported
        ImportError: If required package is not installed
    """
    if config.provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
            
            logger.info(f"Initializing OpenAI embeddings with model: {config.model}")
            
            openai_kwargs: dict = {"model": config.model}
            if config.api_key:
                openai_kwargs["api_key"] = config.api_key
            
            return OpenAIEmbeddings(**openai_kwargs)  # type: ignore
        
        except ImportError as e:
            logger.error("OpenAI package not installed. Install with: pip install langchain-openai")
            raise ImportError(
                "langchain-openai is required for OpenAI embeddings. "
                "Install with: pip install langchain-openai"
            ) from e
    
    elif config.provider == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
            
            logger.info(f"Initializing Ollama embeddings with model: {config.model}")
            
            ollama_kwargs: dict = {"model": config.model}
            if config.base_url:
                ollama_kwargs["base_url"] = config.base_url
            
            return OllamaEmbeddings(**ollama_kwargs)  # type: ignore
        
        except ImportError as e:
            logger.error("Ollama package not installed. Install with: pip install langchain-ollama")
            raise ImportError(
                "langchain-ollama is required for Ollama embeddings. "
                "Install with: pip install langchain-ollama"
            ) from e
    
    else:
        raise ValueError(f"Unsupported embedding provider: {config.provider}")