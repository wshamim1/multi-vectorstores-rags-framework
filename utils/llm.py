"""LLM (Language Model) factory for OpenAI and Ollama."""
from typing import Union
from langchain_core.language_models import BaseChatModel
from config import EmbeddingConfig
from utils.logger import get_logger

logger = get_logger(__name__)

def get_llm_model(config: EmbeddingConfig) -> BaseChatModel:
    """Get LLM model based on configuration.
    
    Uses the same provider as embeddings for consistency.
    
    Args:
        config: Embedding configuration (provider determines LLM)
    
    Returns:
        Chat model instance (OpenAI or Ollama)
    
    Raises:
        ValueError: If provider is not supported
        ImportError: If required package is not installed
    """
    if config.provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
            
            logger.info("Initializing OpenAI Chat model: gpt-4o-mini")
            
            kwargs = {
                "model": "gpt-4o-mini",
                "temperature": 0.7,
            }
            if config.api_key:
                kwargs["api_key"] = config.api_key
            
            return ChatOpenAI(**kwargs)  # type: ignore
        
        except ImportError as e:
            logger.error("OpenAI package not installed. Install with: pip install langchain-openai")
            raise ImportError(
                "langchain-openai is required for OpenAI chat. "
                "Install with: pip install langchain-openai"
            ) from e
    
    elif config.provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
            
            logger.info("Initializing Ollama Chat model: llama3.2")
            
            kwargs = {
                "model": "llama3.2",
                "temperature": 0.7,
            }
            if config.base_url:
                kwargs["base_url"] = config.base_url
            
            return ChatOllama(**kwargs)  # type: ignore
        
        except ImportError as e:
            logger.error("Ollama package not installed. Install with: pip install langchain-ollama")
            raise ImportError(
                "langchain-ollama is required for Ollama chat. "
                "Install with: pip install langchain-ollama"
            ) from e
    
    else:
        raise ValueError(f"Unsupported LLM provider: {config.provider}")
