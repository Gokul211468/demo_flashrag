import os
import sys

# Add src to path so we can import our modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.components.base import Document, Query
from src.components.retrievers.dense_retriever import DenseRetriever
from src.components.generators.hf_generator import HuggingFaceGenerator
from src.config.config import RAGConfig
from src.my_datasets.dataset_loader import DatasetLoader
from src.evaluation.evaluator import RAGEvaluator

def quick_test():
    """Quick test of the RAG system"""
    print("🚀 Starting RAG Toolkit Quick Test...")
    
    # Create sample data
    print("📊 Creating sample data...")
    loader = DatasetLoader()
    loader.create_sample_dataset()
    
    # Load the data
    documents = loader.load_corpus("sample_corpus.jsonl")
    queries, ground_truth = loader.load_queries("sample_queries.jsonl")
    
    print(f"✅ Loaded {len(documents)} documents and {len(queries)} queries")
    
    # Initialize components
    print("🔧 Initializing components...")
    
    try:
        # Retriever
        retriever = DenseRetriever()
        print("  Building search index...")
        retriever.build_index(documents)
        
        # Generator (using a smaller model for quick testing)
        generator = HuggingFaceGenerator("microsoft/DialoGPT-small")
        
        print("✅ Components initialized successfully!")
        
        # Test with one query
        print("⚡ Testing pipeline...")
        test_query = queries[0]
        
        # Retrieve documents
        retrieved_docs = retriever.retrieve(test_query, top_k=3)
        print(f"  Retrieved {len(retrieved_docs)} documents")
        
        # Generate answer
        answer = generator.generate(test_query.text, retrieved_docs)
        print(f"  Generated answer: {answer[:100]}...")
        
        # Evaluate
        evaluator = RAGEvaluator()
        result = {
            'query': test_query.text,
            'answer': answer,
            'retrieved_documents': [
                {'id': doc.id, 'content': doc.content, 'score': doc.score}
                for doc in retrieved_docs
            ]
        }
        
        metrics = evaluator.evaluate_batch([result], [ground_truth[0]])
        print(f"  Evaluation metrics: {metrics}")
        
        print("🎉 Quick test completed successfully!")
        print("\nNext steps:")
        print("1. Run 'python main.py' for full interactive setup")
        print("2. Try different models and configurations")
        print("3. Add your own data")
        
    except Exception as e:
        print(f"❌ Error during testing: {str(e)}")
        print("Make sure you have all required dependencies installed:")
        print("pip install -r requirements.txt")
        raise

if __name__ == "__main__":
    quick_test()