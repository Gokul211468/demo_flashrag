import re
from typing import List, Dict, Any
from collections import Counter
import string

class RAGMetrics:
    """Evaluation metrics for RAG systems"""
    
    @staticmethod
    def exact_match(predicted: str, reference: List[str]) -> float:
        """Exact match accuracy"""
        predicted_normalized = RAGMetrics._normalize_answer(predicted)
        for ref in reference:
            if predicted_normalized == RAGMetrics._normalize_answer(ref):
                return 1.0
        return 0.0
    
    @staticmethod
    def f1_score(predicted: str, reference: List[str]) -> float:
        """Token-level F1 score"""
        predicted_tokens = RAGMetrics._normalize_answer(predicted).split()
        
        best_f1 = 0.0
        for ref in reference:
            ref_tokens = RAGMetrics._normalize_answer(ref).split()
            
            if len(predicted_tokens) == 0 and len(ref_tokens) == 0:
                f1 = 1.0
            elif len(predicted_tokens) == 0 or len(ref_tokens) == 0:
                f1 = 0.0
            else:
                common_tokens = Counter(predicted_tokens) & Counter(ref_tokens)
                num_common = sum(common_tokens.values())
                
                precision = num_common / len(predicted_tokens)
                recall = num_common / len(ref_tokens)
                
                f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            best_f1 = max(best_f1, f1)
        
        return best_f1
    
    @staticmethod
    def retrieval_precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
        """Precision@K for retrieval"""
        retrieved_k = retrieved_ids[:k]
        relevant_retrieved = len(set(retrieved_k) & set(relevant_ids))
        return relevant_retrieved / k if k > 0 else 0.0
    
    @staticmethod
    def retrieval_recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
        """Recall@K for retrieval"""
        retrieved_k = retrieved_ids[:k]
        relevant_retrieved = len(set(retrieved_k) & set(relevant_ids))
        return relevant_retrieved / len(relevant_ids) if len(relevant_ids) > 0 else 0.0
    
    @staticmethod
    def _normalize_answer(answer: str) -> str:
        """Normalize answer for evaluation"""
        # Convert to lowercase
        answer = answer.lower()
        
        # Remove punctuation
        answer = ''.join(char for char in answer if char not in string.punctuation)
        
        # Remove articles
        answer = re.sub(r'\b(a|an|the)\b', ' ', answer)
        
        # Remove extra whitespace
        answer = ' '.join(answer.split())
        
        return answer