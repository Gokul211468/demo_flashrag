from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from ..components.base import Document, Query
from ..config.config import RAGConfig

class BasePipeline(ABC):
    """Base class for RAG pipelines"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.retriever = None
        self.generator = None
        self.reranker = None
        
    @abstractmethod
    def run(self, queries: List[Query]) -> List[Dict[str, Any]]:
        """Execute the RAG pipeline"""
        pass