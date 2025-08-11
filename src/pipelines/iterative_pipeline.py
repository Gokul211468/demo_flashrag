from typing import List, Dict, Any
from .base_pipeline import BasePipeline
from ..components.base import Query, Document
from ..components.retrievers.dense_retriever import DenseRetriever
from ..components.generators.hf_generator import HuggingFaceGenerator

class IterativePipeline(BasePipeline):
    """Iterative RAG: Multiple rounds of retrieval and generation"""
    
    def __init__(self, config, documents: List[Document], max_iterations: int = 3):
        super().__init__(config)
        self.max_iterations = max_iterations
        
        # Initialize components
        self.retriever = DenseRetriever(config.retriever.model_name)
        self.retriever.build_index(documents)
        self.generator = HuggingFaceGenerator(config.generator.model_name)
    
    def run(self, queries: List[Query]) -> List[Dict[str, Any]]:
        """Execute iterative RAG pipeline"""
        results = []
        
        for query in queries:
            all_retrieved_docs = []
            current_query = query.text
            iteration_results = []
            
            for iteration in range(self.max_iterations):
                # Retrieve documents
                retrieved_docs = self.retriever.retrieve(
                    Query(current_query), 
                    top_k=self.config.retriever.top_k
                )
                all_retrieved_docs.extend(retrieved_docs)
                
                # Generate answer
                answer = self.generator.generate(current_query, retrieved_docs)
                
                iteration_results.append({
                    "iteration": iteration + 1,
                    "query": current_query,
                    "retrieved_docs": len(retrieved_docs),
                    "answer": answer
                })
                
                # Check if we need another iteration (simplified logic)
                if "I need more information" not in answer.lower():
                    break
                
                # Update query for next iteration (simplified)
                current_query = f"{query.text} Additional context: {answer}"
            
            result = {
                "original_query": query.text,
                "iterations": iteration_results,
                "final_answer": iteration_results[-1]["answer"],
                "total_documents_retrieved": len(all_retrieved_docs)
            }
            results.append(result)
        
        return results