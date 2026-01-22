"""Example: Retrieve documents from a vector store.

This script demonstrates how to query a vector store and retrieve relevant documents.
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import AppConfig
from utils import get_embedding_model
from vectorstores import create_vector_store
from utils.logger import get_logger

logger = get_logger(__name__)

def main():
    """Main function to retrieve documents."""
    # Load configuration from environment
    config = AppConfig.from_env()
    
    logger.info("=== Document Retrieval Example ===")
    logger.info(f"Embedding Provider: {config.embedding.provider}")
    logger.info(f"Embedding Model: {config.embedding.model}")
    logger.info(f"Vector Store: {config.vector_store.provider}")
    
    # Initialize components
    embedding = get_embedding_model(config.embedding)
    vector_store = create_vector_store(config.vector_store, embedding)
    
    # Query the vector store
    query = input("\nEnter your query: ").strip()
    
    if not query:
        logger.warning("Empty query provided")
        return
    
    logger.info(f"Searching for: '{query}'")
    
    # Retrieve documents
    k = 3  # Number of documents to retrieve
    results = vector_store.similarity_search(query, k=k)
    
    # Display results
    logger.info(f"\n=== Retrieved {len(results)} Documents ===\n")
    
    for i, doc in enumerate(results, 1):
        logger.info(f"--- Document {i} ---")
        content = doc.page_content[:500]  # Show first 500 chars
        logger.info(f"Content: {content}...")
        
        # Show metadata if available
        if doc.metadata:
            logger.info(f"Metadata: {doc.metadata}")
        logger.info("")
    
    if not results:
        logger.warning("No documents found. Make sure you've run store_documents.py first.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)