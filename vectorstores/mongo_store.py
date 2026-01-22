from typing import List, Any, Optional
from langchain_core.documents import Document
from .base_store import BaseVectorStore

try:
    from langchain_community.vectorstores import MongoDBAtlasVectorSearch
    import pymongo
    MONGODB_AVAILABLE = True
except ImportError:
    MongoDBAtlasVectorSearch = None
    pymongo = None
    MONGODB_AVAILABLE = False

class MongoDBVectorStore(BaseVectorStore):
    def __init__(
        self,
        embedding=None,
        connection_string: Optional[str] = None,
        database_name: Optional[str] = None,
        collection_name: Optional[str] = None,
        index_name: Optional[str] = None,
        collection=None
    ):
        self.embedding = embedding
        self.connection_string = connection_string
        self.database_name = database_name
        self.collection_name = collection_name
        self.index_name = index_name
        self.collection = collection
        self._inner = None
        
        # If connection details provided, create collection
        if MONGODB_AVAILABLE and connection_string and database_name and collection_name and not collection:
            client = pymongo.MongoClient(connection_string)
            db = client[database_name]
            self.collection = db[collection_name]

    def connect(self, **kwargs):
        return None

    def add_documents(self, documents: List[Document]) -> None:
        if MONGODB_AVAILABLE and self.collection is not None:
            self._inner = MongoDBAtlasVectorSearch.from_documents(
                documents,
                self.embedding,
                collection=self.collection,
                index_name=self.index_name,
            )
        else:
            from .inmemory_store import InMemoryVectorStore

            if not hasattr(self, "_fallback"):
                self._fallback = InMemoryVectorStore(self.embedding)
            self._fallback.add_documents(documents)

    def similarity_search(self, query: str, k: int = 4, **kwargs) -> List[Document]:
        """Search for similar documents using MongoDB Atlas."""
        if MONGODB_AVAILABLE and self._inner is not None:
            return self._inner.similarity_search(query, k=k, **kwargs)
        elif hasattr(self, "_fallback"):
            return self._fallback.similarity_search(query, k=k, **kwargs)
        return []

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """Retrieve documents (alias for similarity_search)."""
        return self.similarity_search(query, k=k)