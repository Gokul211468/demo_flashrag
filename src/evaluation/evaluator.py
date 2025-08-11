from typing import List, Dict, Any
from .metrics import RAGMetrics

class RAGEvaluator:
    """Evaluator for RAG systems"""
    
    def __init__(self):
        self.metrics = RAGMetrics()
    
    def evaluate_batch(self, results: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]) -> Dict[str, float]:
        """Evaluate a batch of RAG results"""
        if len(results) != len(ground_truth):
            raise ValueError("Results and ground truth must have same length")
        
        # Initialize metric accumulators
        exact_matches = []
        f1_scores = []
        precision_scores = []
        recall_scores = []
        
        for result, gt in zip(results, ground_truth):
            # Extract predictions and references
            if isinstance(result, dict) and 'answer' in result:
                predicted = result['answer']
            else:
                predicted = str(result)
                
            if isinstance(gt, dict) and 'answers' in gt:
                reference = gt['answers']
            elif isinstance(gt, dict) and 'answer' in gt:
                reference = [gt['answer']]
            else:
                reference = [str(gt)]
            
            # Calculate generation metrics
            em = self.metrics.exact_match(predicted, reference)
            f1 = self.metrics.f1_score(predicted, reference)
            
            exact_matches.append(em)
            f1_scores.append(f1)
            
            # Calculate retrieval metrics if available
            if isinstance(result, dict) and 'retrieved_documents' in result:
                retrieved_ids = [doc['id'] for doc in result['retrieved_documents']]
                if isinstance(gt, dict) and 'relevant_docs' in gt:
                    relevant_ids = gt['relevant_docs']
                    
                    prec = self.metrics.retrieval_precision_at_k(retrieved_ids, relevant_ids, k=5)
                    rec = self.metrics.retrieval_recall_at_k(retrieved_ids, relevant_ids, k=5)
                    
                    precision_scores.append(prec)
                    recall_scores.append(rec)
        
        # Calculate averages
        evaluation_results = {
            'exact_match': sum(exact_matches) / len(exact_matches),
            'f1_score': sum(f1_scores) / len(f1_scores),
        }
        
        if precision_scores:
            evaluation_results['retrieval_precision@5'] = sum(precision_scores) / len(precision_scores)
        if recall_scores:
            evaluation_results['retrieval_recall@5'] = sum(recall_scores) / len(recall_scores)
        
        return evaluation_results