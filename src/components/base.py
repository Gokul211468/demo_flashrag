from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

@dataclass
class Document:
    """Basic document structure"""
    id: str
    content: str
    metadata: Optional[Dict[str, Any]] = None
    score: Optional[float] = None

@dataclass
class Query:
    """Query structure"""
    text: str
    metadata: Optional[Dict[str, Any]] = None

class BaseRetriever(ABC):
    """Base class for all retrievers"""
    
    @abstractmethod
    def retrieve(self, query: Query, top_k: int = 5) -> List[Document]:
        """Retrieve relevant documents"""
        pass
    
    @abstractmethod
    def build_index(self, documents: List[Document]) -> None:
        """Build search index"""
        pass

class BaseGenerator(ABC):
    """Base class for all generators"""
    
    @abstractmethod
    def generate(self, query: str, context: List[Document]) -> str:
        """Generate answer given query and context"""
        pass

class BaseReranker(ABC):
    """Base class for rerankers"""
    
    @abstractmethod
    def rerank(self, query: Query, documents: List[Document]) -> List[Document]:
        """Rerank documents based on relevance"""
        pass