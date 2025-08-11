import json
import os
from typing import List, Dict, Any, Tuple
from ..components.base import Document, Query

class DatasetLoader:
    """Load and manage RAG datasets"""
    
    def __init__(self, data_dir: str = "data/"):
        self.data_dir = data_dir
    
    def load_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        """Load JSONL file"""
        if os.path.isabs(file_path) or file_path.startswith("data/"):
            full_path = file_path
        else:
            full_path = os.path.join(self.data_dir, file_path)

        data = []
        
        with open(full_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        
        return data
    
    def load_corpus(self, corpus_file: str) -> List[Document]:
        """Load document corpus"""
        corpus_data = self.load_jsonl(corpus_file)
        documents = []
        
        for item in corpus_data:
            doc = Document(
                id=item['id'],
                content=item['contents'],  # Note: FlashRAG uses 'contents'
                metadata=item.get('metadata', {})
            )
            documents.append(doc)
        
        return documents
    
    def load_queries(self, query_file: str) -> Tuple[List[Query], List[Dict[str, Any]]]:
        """Load queries with ground truth"""
        query_data = self.load_jsonl(query_file)
        queries = []
        ground_truth = []
        
        for item in query_data:
            query = Query(
                text=item['question'],
                metadata=item.get('metadata', {})
            )
            queries.append(query)
            
            # Ground truth
            gt = {
                'id': item['id'],
                'answers': item['golden_answers'],
                'relevant_docs': item.get('relevant_docs', [])
            }
            ground_truth.append(gt)
        
        return queries, ground_truth
    
    def create_sample_dataset(self, output_dir: str = None):
        """Create a sample dataset for testing"""
        if output_dir is None:
            output_dir = self.data_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Sample corpus
        corpus = [
            {"id": "1", "contents": "Python is a high-level programming language known for its simplicity and readability."},
            {"id": "2", "contents": "Machine learning is a subset of artificial intelligence that uses algorithms to learn patterns from data."},
            {"id": "3", "contents": "Natural language processing (NLP) is a field that focuses on the interaction between computers and human language."},
            {"id": "4", "contents": "Deep learning uses neural networks with multiple layers to model and understand complex patterns."},
            {"id": "5", "contents": "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation."}
        ]
        
        # Sample queries
        queries = [
            {
                "id": "q1",
                "question": "What is Python?",
                "golden_answers": ["Python is a high-level programming language known for its simplicity and readability."],
                "relevant_docs": ["1"]
            },
            {
                "id": "q2", 
                "question": "How does machine learning work?",
                "golden_answers": ["Machine learning uses algorithms to learn patterns from data."],
                "relevant_docs": ["2"]
            },
            {
                "id": "q3",
                "question": "What is RAG?",
                "golden_answers": ["Retrieval-Augmented Generation combines information retrieval with text generation."],
                "relevant_docs": ["5"]
            }
        ]
        
        # Write files
        with open(os.path.join(output_dir, "sample_corpus.jsonl"), 'w') as f:
            for item in corpus:
                f.write(json.dumps(item) + '\n')
        
        with open(os.path.join(output_dir, "sample_queries.jsonl"), 'w') as f:
            for item in queries:
                f.write(json.dumps(item) + '\n')
        
        print(f"Sample dataset created in {output_dir}")