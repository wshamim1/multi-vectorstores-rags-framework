from typing import List
from langchain_core.documents import Document
from .base_store import BaseVectorStore

class InMemoryVectorStore(BaseVectorStore):
    """A minimal in-memory vector store used as a fallback for provider adapters.

    This implementation stores documents and does simple substring matching as a
    similarity fallback when embeddings are not available.
    """

    def __init__(self, embedding=None):
        self._docs = []
        self.embedding = embedding

    def connect(self, **kwargs):
        return None

    def add_documents(self, documents: List[Document]) -> None:
        # store documents (expecting each doc to have .page_content or similar)
        self._docs.extend(documents)

    def similarity_search(self, query: str, k: int = 4, **kwargs) -> List[Document]:
        """Search for similar documents using naive substring matching."""
        # naive substring scoring fallback
        scores = []
        q = query.lower()
        for d in self._docs:
            text = getattr(d, "page_content", str(d)).lower()
            score = text.count(q)
            scores.append((score, d))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [d for s, d in scores[:k]]

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """Retrieve documents (alias for similarity_search)."""
        return self.similarity_search(query, k=k)