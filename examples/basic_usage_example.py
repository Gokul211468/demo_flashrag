import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.config.config import RAGConfig
from src.pipelines.pipeline_factory import PipelineFactory
from src.my_datasets.dataset_loader import DatasetLoader
from src.evaluation.evaluator import RAGEvaluator

def main():
    print("🚀 RAG Toolkit - Basic Usage Example")
    
    # 1. Create sample data
    print("📊 Setting up data...")
    loader = DatasetLoader()
    loader.create_sample_dataset()
    
    # 2. Load data
    documents = loader.load_corpus("sample_corpus.jsonl")
    queries, ground_truth = loader.load_queries("sample_queries.jsonl")
    
    print(f"✅ Loaded {len(documents)} documents, {len(queries)} queries")
    
    # 3. Create configuration
    config = RAGConfig()
    print(f"🔧 Using config: {config.retriever.type} retriever + {config.generator.type} generator")
    
    # 4. Create and run pipeline
    pipeline = PipelineFactory.create("sequential", config, documents)
    results = pipeline.run(queries)
    
    print(f"⚡ Processed {len(results)} queries")
    
    # 5. Evaluate
    evaluator = RAGEvaluator()
    metrics = evaluator.evaluate_batch(results, ground_truth)
    
    print("\n📊 Results:")
    for metric, score in metrics.items():
        print(f"  {metric}: {score:.3f}")
    
    # 6. Show examples
    print(f"\n💡 Sample Q&A:")
    for i, result in enumerate(results[:2]):
        print(f"  Q: {result['query']}")
        print(f"  A: {result['answer'][:100]}...")
        print(f"  Retrieved: {len(result['retrieved_documents'])} docs\n")

if __name__ == "__main__":
    main()