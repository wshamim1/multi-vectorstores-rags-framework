"""Example: Store documents in a vector store.

This script demonstrates how to load a PDF and store it in a vector store.
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import AppConfig
from loaders import PDFLoader
from utils import get_embedding_model
from vectorstores import create_vector_store
from utils.logger import get_logger

logger = get_logger(__name__)

def main():
    """Main function to store documents."""
    # Load configuration from environment
    config = AppConfig.from_env()
    
    logger.info("=== Document Storage Example ===")
    logger.info(f"Embedding Provider: {config.embedding.provider}")
    logger.info(f"Embedding Model: {config.embedding.model}")
    logger.info(f"Vector Store: {config.vector_store.provider}")
    
    # Initialize components
    embedding = get_embedding_model(config.embedding)
    vector_store = create_vector_store(config.vector_store, embedding)
    loader = PDFLoader(
        chunk_size=config.loader.chunk_size,
        chunk_overlap=config.loader.chunk_overlap
    )
    
    # Load and split PDF
    pdf_path = "data/Solution-Configurator-datastage.pdf"
    
    if not Path(pdf_path).exists():
        logger.error(f"PDF file not found: {pdf_path}")
        logger.info("Please place a PDF file at data/Solution-Configurator-datastage.pdf")
        return
    
    logger.info(f"Loading PDF: {pdf_path}")
    documents = loader.load_and_split(pdf_path)
    
    # Store documents
    logger.info("Storing documents in vector store...")
    vector_store.add_documents(documents)
    
    logger.info("✓ Documents stored successfully!")
    logger.info(f"Total chunks stored: {len(documents)}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)