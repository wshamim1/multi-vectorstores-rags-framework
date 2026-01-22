from typing import List, Any
from langchain_core.documents import Document
from .base_store import BaseVectorStore

try:
    from langchain_elasticsearch import ElasticsearchStore
    ELASTICSEARCH_AVAILABLE = True
except ImportError:
    ElasticsearchStore = None
    ELASTICSEARCH_AVAILABLE = False

class ElasticVectorStore(BaseVectorStore):
    def __init__(self, embedding=None, elasticsearch_url: str = None, index_name: str = None, ssl_verify: dict = None):
        self.embedding = embedding
        self.elasticsearch_url = elasticsearch_url
        self.index_name = index_name
        self.ssl_verify = ssl_verify
        self._inner = None

    def connect(self, **kwargs):
        return None

    def add_documents(self, documents: List[Document]) -> None:
        if ELASTICSEARCH_AVAILABLE:
            self._inner = ElasticsearchStore.from_documents(
                documents,
                self.embedding,
                es_url=self.elasticsearch_url,
                index_name=self.index_name,
                es_params={"verify_certs": self.ssl_verify.get("verify_certs", False)} if self.ssl_verify else {"verify_certs": False},
            )
        else:
            from .inmemory_store import InMemoryVectorStore

            if not hasattr(self, "_fallback"):
                self._fallback = InMemoryVectorStore(self.embedding)
            self._fallback.add_documents(documents)

    def similarity_search(self, query: str, k: int = 4, **kwargs) -> List[Document]:
        """Search for similar documents using Elasticsearch."""
        if ELASTICSEARCH_AVAILABLE and self._inner is not None:
            return self._inner.similarity_search(query, k=k, **kwargs)
        elif hasattr(self, "_fallback"):
            return self._fallback.similarity_search(query, k=k, **kwargs)
        return []

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """Retrieve documents (alias for similarity_search)."""
        return self.similarity_search(query, k=k)