from typing import List, Any
from langchain_core.documents import Document
from .base_store import BaseVectorStore

try:
    from langchain_community.vectorstores import Milvus
    MILVUS_AVAILABLE = True
except ImportError:
    Milvus = None
    MILVUS_AVAILABLE = False

class MilvusVectorStore(BaseVectorStore):
    def __init__(self, embedding=None, connection_args: dict = None, collection_name: str = None):
        self.embedding = embedding
        self.connection_args = connection_args or {}
        self.collection_name = collection_name
        self._inner = None

    def connect(self, **kwargs):
        return None

    def add_documents(self, documents: List[Document]) -> None:
        if MILVUS_AVAILABLE:
            self._inner = Milvus.from_documents(
                documents=documents,
                embedding=self.embedding,
                connection_args=self.connection_args,
                collection_name=self.collection_name,
            )
        else:
            from .inmemory_store import InMemoryVectorStore

            if not hasattr(self, "_fallback"):
                self._fallback = InMemoryVectorStore(self.embedding)
            self._fallback.add_documents(documents)

    def similarity_search(self, query: str, k: int = 4, **kwargs) -> List[Document]:
        """Search for similar documents using Milvus."""
        if MILVUS_AVAILABLE and self._inner is not None:
            return self._inner.similarity_search(query, k=k, **kwargs)
        elif hasattr(self, "_fallback"):
            return self._fallback.similarity_search(query, k=k, **kwargs)
        return []

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """Retrieve documents (alias for similarity_search)."""
        return self.similarity_search(query, k=k)