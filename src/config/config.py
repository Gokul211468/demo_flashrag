from pydantic import BaseModel
from typing import Optional, Dict, Any

class RetrieverConfig(BaseModel):
    type: str = "dense"  # dense, sparse, hybrid
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 5
    
class GeneratorConfig(BaseModel):
    type: str = "huggingface"  # huggingface, openai, anthropic
    model_name: str = "microsoft/DialoGPT-medium"
    max_tokens: int = 150
    temperature: float = 0.7

class RAGConfig(BaseModel):
    retriever: RetrieverConfig = RetrieverConfig()
    generator: GeneratorConfig = GeneratorConfig()
    data_path: str = "data/"
    output_path: str = "outputs/"
    
    class Config:
        extra = "allow"