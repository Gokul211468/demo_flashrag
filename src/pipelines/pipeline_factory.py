from typing import Dict, Type, List
from .base_pipeline import BasePipeline
from .sequential_pipeline import SequentialPipeline
from .iterative_pipeline import IterativePipeline
from ..config.config import RAGConfig
from ..components.base import Document

class PipelineFactory:
    """Factory for creating different pipeline types"""
    
    _pipelines: Dict[str, Type[BasePipeline]] = {
        "sequential": SequentialPipeline,
        "iterative": IterativePipeline,
    }
    
    @classmethod
    def create(cls, pipeline_type: str, config: RAGConfig, documents: List[Document]) -> BasePipeline:
        """Create a pipeline instance"""
        if pipeline_type not in cls._pipelines:
            raise ValueError(f"Unknown pipeline type: {pipeline_type}")
        
        return cls._pipelines[pipeline_type](config, documents)
    
    @classmethod
    def register(cls, name: str, pipeline_class: Type[BasePipeline]):
        """Register a new pipeline type"""
        cls._pipelines[name] = pipeline_class
    
    @classmethod
    def list_available(cls) -> List[str]:
        """List all available pipeline types"""
        return list(cls._pipelines.keys())