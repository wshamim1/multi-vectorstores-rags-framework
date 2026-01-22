"""Database management utilities for vector stores."""
import os
import shutil
import time
from typing import Optional
from utils.logger import get_logger

logger = get_logger(__name__)

class PineconeManager:
    """Manage Pinecone indexes."""
    
    @staticmethod
    def delete_index(api_key: str, index_name: str) -> tuple[bool, str]:
        """Delete a Pinecone index.
        
        Args:
            api_key: Pinecone API key
            index_name: Name of the index to delete
            
        Returns:
            Tuple of (success, message)
        """
        try:
            from pinecone import Pinecone
            
            pc = Pinecone(api_key=api_key)
            pc.delete_index(index_name)
            
            logger.info(f"Deleted Pinecone index: {index_name}")
            return True, f"Successfully deleted index: {index_name}"
        except Exception as e:
            logger.error(f"Error deleting Pinecone index: {e}")
            return False, f"Error: {str(e)}"
    
    @staticmethod
    def create_index(
        api_key: str,
        index_name: str,
        dimension: int,
        metric: str = "cosine",
        cloud: str = "aws",
        region: str = "us-east-1"
    ) -> tuple[bool, str]:
        """Create a Pinecone index.
        
        Args:
            api_key: Pinecone API key
            index_name: Name of the index to create
            dimension: Vector dimension
            metric: Distance metric
            cloud: Cloud provider
            region: Cloud region
            
        Returns:
            Tuple of (success, message)
        """
        try:
            from pinecone import Pinecone, ServerlessSpec
            
            pc = Pinecone(api_key=api_key)
            
            pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(cloud=cloud, region=region)
            )
            
            logger.info(f"Created Pinecone index: {index_name} with {dimension} dimensions")
            return True, f"Successfully created index: {index_name} with {dimension} dimensions"
        except Exception as e:
            logger.error(f"Error creating Pinecone index: {e}")
            return False, f"Error: {str(e)}"
    
    @staticmethod
    def recreate_index(
        api_key: str,
        index_name: str,
        dimension: int,
        metric: str = "cosine",
        cloud: str = "aws",
        region: str = "us-east-1"
    ) -> tuple[bool, str]:
        """Delete and recreate a Pinecone index.
        
        Args:
            api_key: Pinecone API key
            index_name: Name of the index
            dimension: Vector dimension
            metric: Distance metric
            cloud: Cloud provider
            region: Cloud region
            
        Returns:
            Tuple of (success, message)
        """
        try:
            from pinecone import Pinecone, ServerlessSpec
            
            pc = Pinecone(api_key=api_key)
            
            # Delete if exists
            if index_name in pc.list_indexes().names():
                pc.delete_index(index_name)
                logger.info(f"Deleted existing index: {index_name}")
                time.sleep(2)  # Wait for deletion to complete
            
            # Create new index
            pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(cloud=cloud, region=region)
            )
            
            logger.info(f"Recreated Pinecone index: {index_name} with {dimension} dimensions")
            return True, f"Successfully recreated index: {index_name} with {dimension} dimensions"
        except Exception as e:
            logger.error(f"Error recreating Pinecone index: {e}")
            return False, f"Error: {str(e)}"

class AstraDBManager:
    """Manage Astra DB collections."""
    
    @staticmethod
    def delete_collection(token: str, api_endpoint: str, collection_name: str) -> tuple[bool, str]:
        """Delete an Astra DB collection.
        
        Args:
            token: Astra DB token
            api_endpoint: Astra DB API endpoint
            collection_name: Name of the collection to delete
            
        Returns:
            Tuple of (success, message)
        """
        try:
            from astrapy import DataAPIClient
            
            client = DataAPIClient(token)
            database = client.get_database(api_endpoint)
            database.drop_collection(collection_name)
            
            logger.info(f"Deleted Astra DB collection: {collection_name}")
            return True, f"Successfully deleted collection: {collection_name}"
        except Exception as e:
            logger.error(f"Error deleting Astra DB collection: {e}")
            return False, f"Error: {str(e)}"
    
    @staticmethod
    def create_collection(
        token: str,
        api_endpoint: str,
        collection_name: str,
        dimension: int,
        metric: str = "cosine"
    ) -> tuple[bool, str]:
        """Create an Astra DB collection.
        
        Note: Astra DB collections are automatically created by LangChain when first used.
        This method just confirms the collection will be created on first use.
        
        Args:
            token: Astra DB token
            api_endpoint: Astra DB API endpoint
            collection_name: Name of the collection to create
            dimension: Vector dimension (informational only)
            metric: Distance metric (informational only)
            
        Returns:
            Tuple of (success, message)
        """
        try:
            logger.info(f"Astra DB collection '{collection_name}' will be created automatically on first use with {dimension} dimensions")
            return True, f"Collection '{collection_name}' will be created automatically on first use with {dimension} dimensions"
        except Exception as e:
            logger.error(f"Error: {e}")
            return False, f"Error: {str(e)}"
    
    @staticmethod
    def recreate_collection(
        token: str,
        api_endpoint: str,
        collection_name: str,
        dimension: int,
        metric: str = "cosine"
    ) -> tuple[bool, str]:
        """Delete an Astra DB collection (it will be recreated automatically on next use).
        
        Args:
            token: Astra DB token
            api_endpoint: Astra DB API endpoint
            collection_name: Name of the collection
            dimension: Vector dimension (informational only)
            metric: Distance metric (informational only)
            
        Returns:
            Tuple of (success, message)
        """
        try:
            from astrapy import DataAPIClient
            
            client = DataAPIClient(token)
            database = client.get_database(api_endpoint)
            
            # Delete if exists
            try:
                database.drop_collection(collection_name)
                logger.info(f"Deleted existing collection: {collection_name}")
            except:
                pass  # Collection might not exist
            
            logger.info(f"Collection '{collection_name}' deleted. It will be recreated automatically with {dimension} dimensions on next use")
            return True, f"Collection '{collection_name}' deleted. It will be recreated automatically with {dimension} dimensions on next use"
        except Exception as e:
            logger.error(f"Error recreating Astra DB collection: {e}")
            return False, f"Error: {str(e)}"

class ChromaDBManager:
    """Manage ChromaDB local storage."""
    
    @staticmethod
    def clear_data(persist_dir: str = "./local-dbs/chroma_data") -> tuple[bool, str]:
        """Clear ChromaDB local data.
        
        Args:
            persist_dir: Directory where ChromaDB data is stored
            
        Returns:
            Tuple of (success, message)
        """
        try:
            if os.path.exists(persist_dir):
                shutil.rmtree(persist_dir)
                logger.info(f"Cleared ChromaDB data from {persist_dir}")
                return True, f"Successfully cleared ChromaDB data from {persist_dir}"
            else:
                return True, "No ChromaDB data to clear"
        except Exception as e:
            logger.error(f"Error clearing ChromaDB data: {e}")
            return False, f"Error: {str(e)}"

def get_embedding_dimension(model_name: str) -> int:
    """Get the dimension for an embedding model.
    
    Args:
        model_name: Name of the embedding model
        
    Returns:
        Dimension of the embedding model
    """
    dimension_map = {
        "text-embedding-3-large": 3072,
        "text-embedding-3-small": 1536,
        "text-embedding-ada-002": 1536,
        "nomic-embed-text": 768,
    }
    return dimension_map.get(model_name, 1536)

# Made with Bob