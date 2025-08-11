from typing import List, Dict, Any
from .base_pipeline import BasePipeline
from ..components.base import Query, Document
from ..components.retrievers.dense_retriever import DenseRetriever
from ..components.generators.hf_generator import HuggingFaceGenerator

class SequentialPipeline(BasePipeline):
    """Standard RAG: Query -> Retrieve -> Generate"""
    
    def __init__(self, config, documents: List[Document]):
        super().__init__(config)
        
        # Initialize retriever
        self.retriever = DenseRetriever(config.retriever.model_name)
        self.retriever.build_index(documents)
        
        # Initialize generator
        self.generator = HuggingFaceGenerator(config.generator.model_name)
    
    def run(self, queries: List[Query]) -> List[Dict[str, Any]]:
        """Execute sequential RAG pipeline"""
        results = []
        
        for query in queries:
            # Step 1: Retrieve relevant documents
            retrieved_docs = self.retriever.retrieve(
                query, 
                top_k=self.config.retriever.top_k
            )
            
            # Step 2: Generate answer
            answer = self.generator.generate(query.text, retrieved_docs)
            
            # Store results
            result = {
                "query": query.text,
                "retrieved_documents": [
                    {"id": doc.id, "content": doc.content, "score": doc.score}
                    for doc in retrieved_docs
                ],
                "answer": answer
            }
            results.append(result)
        
        return results