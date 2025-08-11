import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from ..base import BaseRetriever, Document, Query
from typing import List

class DenseRetriever(BaseRetriever):
    """Dense retrieval using sentence transformers"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
    
    def build_index(self, documents: List[Document]) -> None:
        """Build FAISS index"""
        self.documents = documents
        
        # Generate embeddings
        texts = [doc.content for doc in documents]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype('float32'))
    
    def retrieve(self, query: Query, top_k: int = 5) -> List[Document]:
        """Retrieve top-k documents"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Encode query
        query_embedding = self.model.encode([query.text])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Return documents with scores
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # Valid index
                doc = self.documents[idx]
                doc.score = float(score)
                results.append(doc)
        
        return results