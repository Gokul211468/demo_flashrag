import os
import json
from typing import Dict, Any, List
from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from ..config.config import RAGConfig
from ..pipelines.pipeline_factory import PipelineFactory
from ..my_datasets.dataset_loader import DatasetLoader
from ..evaluation.evaluator import RAGEvaluator
from .config_manager import ConfigManager

class InteractiveCLI:
    """Interactive CLI for configuring and running RAG pipelines"""
    
    def __init__(self):
        self.console = Console()
        self.config_manager = ConfigManager()
        
    def run_interactive_setup(self):
        """Run the full interactive setup process"""
        self.console.print(Panel.fit("🚀 Welcome to RAG Toolkit!", style="bold blue"))
        
        # Step 1: Choose or create dataset
        corpus_path, queries_path = self._setup_data()
        
        # Step 2: Configure pipeline
        config = self._configure_pipeline()
        config['corpus_path'] = corpus_path
        config['queries_path'] = queries_path
        
        # Step 3: Save configuration
        if Confirm.ask("Would you like to save this configuration?"):
            config_name = Prompt.ask("Enter configuration name", default="my_rag_config")
            self.config_manager.save_config(config, f"{config_name}.json")
            self.console.print(f"✅ Configuration saved as {config_name}.json")
        
        # Step 4: Run pipeline
        if Confirm.ask("Would you like to run the pipeline now?"):
            self._run_pipeline_with_config(config)
    
    def _setup_data(self) -> tuple:
        """Setup data sources"""
        self.console.print("\n📊 [bold]Data Setup[/bold]")
        
        # Check for existing data
        data_options = []
        if os.path.exists("data/"):
            for file in os.listdir("data/"):
                if file.endswith(".jsonl"):
                    data_options.append(file)
        
        if data_options:
            self.console.print("Found existing data files:")
            for i, file in enumerate(data_options, 1):
                self.console.print(f"  {i}. {file}")
        
        data_choice = Prompt.ask(
            "Choose data option",
            choices=["existing", "sample", "custom"],
            default="sample"
        )
        
        if data_choice == "sample":
            # Create sample data
            self.console.print("Creating sample dataset...")
            loader = DatasetLoader()
            loader.create_sample_dataset()
            return "data/sample_corpus.jsonl", "data/sample_queries.jsonl"
            
        elif data_choice == "existing":
            corpus_file = Prompt.ask("Enter corpus file name", choices=data_options)
            query_file = Prompt.ask("Enter queries file name", choices=data_options)
            return f"data/{corpus_file}", f"data/{query_file}"
            
        else:  # custom
            corpus_path = Prompt.ask("Enter path to corpus file")
            queries_path = Prompt.ask("Enter path to queries file")
            return corpus_path, queries_path
    
    def _configure_pipeline(self) -> Dict[str, Any]:
        """Interactive pipeline configuration"""
        self.console.print("\n⚙️ [bold]Pipeline Configuration[/bold]")
        
        config = {}
        
        # Pipeline type
        pipeline_table = Table(title="Available Pipelines")
        pipeline_table.add_column("Type", style="cyan")
        pipeline_table.add_column("Description")
        pipeline_table.add_row("sequential", "Standard RAG: Query → Retrieve → Generate")
        pipeline_table.add_row("iterative", "Multiple rounds of retrieval and generation")
        
        self.console.print(pipeline_table)
        
        config['pipeline_type'] = Prompt.ask(
            "Choose pipeline type",
            choices=["sequential", "iterative"],
            default="sequential"
        )
        
        # Retriever configuration
        self._configure_retriever(config)
        
        # Generator configuration
        self._configure_generator(config)
        
        # Additional settings
        self._configure_additional_settings(config)
        
        return config
    
    def _configure_retriever(self, config: Dict[str, Any]):
        """Configure retriever settings"""
        self.console.print("\n🔍 [bold]Retriever Configuration[/bold]")
        
        retriever_table = Table(title="Available Retrievers")
        retriever_table.add_column("Type", style="green")
        retriever_table.add_column("Description")
        retriever_table.add_column("Best For")
        
        retriever_table.add_row(
            "dense", 
            "Semantic similarity using embeddings",
            "Semantic search, similar meaning"
        )
        
        self.console.print(retriever_table)
        
        retriever_type = Prompt.ask(
            "Choose retriever type",
            choices=["dense"],
            default="dense"
        )
        
        config['retriever'] = {'type': retriever_type}
        
        if retriever_type == 'dense':
            model_options = [
                "sentence-transformers/all-MiniLM-L6-v2",
                "sentence-transformers/all-mpnet-base-v2", 
                "BAAI/bge-base-en-v1.5",
                "intfloat/e5-base-v2"
            ]
            
            self.console.print("\n📋 [bold]Available Embedding Models[/bold]")
            for i, model in enumerate(model_options, 1):
                self.console.print(f"  {i}. {model}")
            
            model_choice = Prompt.ask(
                "Choose embedding model",
                choices=[str(i) for i in range(1, len(model_options) + 1)] + ["custom"],
                default="1"
            )
            
            if model_choice == "custom":
                model_name = Prompt.ask("Enter model name/path")
            else:
                model_name = model_options[int(model_choice) - 1]
            
            config['retriever']['model_name'] = model_name
        
        # Common retriever settings
        config['retriever']['top_k'] = int(Prompt.ask("Number of documents to retrieve", default="5"))
    
    def _configure_generator(self, config: Dict[str, Any]):
        """Configure generator settings"""
        self.console.print("\n🤖 [bold]Generator Configuration[/bold]")
        
        generator_table = Table(title="Available Generators")
        generator_table.add_column("Type", style="magenta")
        generator_table.add_column("Description") 
        generator_table.add_column("Requirements")
        
        generator_table.add_row(
            "huggingface",
            "Local HuggingFace models",
            "GPU recommended"
        )
        
        self.console.print(generator_table)
        
        generator_type = Prompt.ask(
            "Choose generator type",
            choices=["huggingface"],
            default="huggingface"
        )
        
        config['generator'] = {'type': generator_type}
        
        if generator_type == "huggingface":
            hf_models = [
                "microsoft/DialoGPT-medium",
                "microsoft/DialoGPT-small",
                "google/flan-t5-base"
            ]
            
            self.console.print("\n📋 [bold]Available HF Models[/bold]")
            for i, model in enumerate(hf_models, 1):
                self.console.print(f"  {i}. {model}")
            
            model_choice = Prompt.ask(
                "Choose model",
                choices=[str(i) for i in range(1, len(hf_models) + 1)] + ["custom"],
                default="1"
            )
            
            if model_choice == "custom":
                model_name = Prompt.ask("Enter model name/path")
            else:
                model_name = hf_models[int(model_choice) - 1]
            
            config['generator']['model_name'] = model_name
        
        # Common generator settings
        config['generator']['max_tokens'] = int(Prompt.ask("Max tokens to generate", default="150"))
        config['generator']['temperature'] = float(Prompt.ask("Temperature (0.0-1.0)", default="0.7"))
    
    def _configure_additional_settings(self, config: Dict[str, Any]):
        """Configure additional settings"""
        self.console.print("\n⚙️ [bold]Additional Settings[/bold]")
        
        # Output settings
        config['output_path'] = Prompt.ask("Output directory", default="outputs/")
        config['save_results'] = Confirm.ask("Save detailed results?", default=True)
        
        # Evaluation settings  
        config['run_evaluation'] = Confirm.ask("Run automatic evaluation?", default=True)
    
    def run_from_config(self, config_path: str):
        """Run pipeline from configuration file"""
        config = self.config_manager.load_config(config_path)
        self._run_pipeline_with_config(config)
    
    def run_with_config(self, config: Dict[str, Any]):
        """Run pipeline with given configuration"""
        self._run_pipeline_with_config(config)
    
    def _run_pipeline_with_config(self, config: Dict[str, Any]):
        """Execute RAG pipeline with configuration"""
        self.console.print(Panel("🚀 Running RAG Pipeline", style="bold green"))
        
        try:
            # Load data
            self.console.print("📂 Loading data...")
            loader = DatasetLoader()
            
            documents = loader.load_corpus(config['corpus_path'])
            queries, ground_truth = loader.load_queries(config['queries_path'])
            
            self.console.print(f"✅ Loaded {len(documents)} documents and {len(queries)} queries")
            
            # Create RAG config object
            rag_config = RAGConfig()
            rag_config.retriever.type = config['retriever']['type']
            rag_config.retriever.model_name = config['retriever'].get('model_name', 'sentence-transformers/all-MiniLM-L6-v2')
            rag_config.retriever.top_k = config['retriever'].get('top_k', 5)
            
            rag_config.generator.type = config['generator']['type'] 
            rag_config.generator.model_name = config['generator'].get('model_name', 'microsoft/DialoGPT-medium')
            rag_config.generator.max_tokens = config['generator'].get('max_tokens', 150)
            rag_config.generator.temperature = config['generator'].get('temperature', 0.7)
            
            # Create and run pipeline
            self.console.print("🔧 Initializing pipeline...")
            pipeline = PipelineFactory.create(
                config.get('pipeline_type', 'sequential'),
                rag_config,
                documents
            )
            
            self.console.print("⚡ Running pipeline...")
            with self.console.status("[bold green]Processing queries..."):
                results = pipeline.run(queries)
            
            self.console.print(f"✅ Processed {len(results)} queries")
            
            # Evaluate results
            if config.get('run_evaluation', True):
                self.console.print("📊 Evaluating results...")
                evaluator = RAGEvaluator()
                metrics = evaluator.evaluate_batch(results, ground_truth)
                
                # Display metrics
                metrics_table = Table(title="Evaluation Metrics")
                metrics_table.add_column("Metric", style="cyan")
                metrics_table.add_column("Score", style="green")
                
                for metric, score in metrics.items():
                    metrics_table.add_row(metric, f"{score:.3f}")
                
                self.console.print(metrics_table)
            
            # Save results
            if config.get('save_results', True):
                output_path = config.get('output_path', 'outputs/')
                os.makedirs(output_path, exist_ok=True)
                
                results_file = os.path.join(output_path, 'results.json')
                with open(results_file, 'w') as f:
                    json.dump(results, f, indent=2)
                
                self.console.print(f"💾 Results saved to {results_file}")
            
            # Show sample results
            self._display_sample_results(results[:3])
            
        except Exception as e:
            self.console.print(f"❌ Error: {str(e)}", style="bold red")
            raise
    
    def _display_sample_results(self, results: List[Dict[str, Any]]):
        """Display sample results"""
        self.console.print("\n📋 [bold]Sample Results[/bold]")
        
        for i, result in enumerate(results, 1):
            panel_content = f"""
[bold cyan]Query {i}:[/bold cyan] {result['query']}

[bold green]Answer:[/bold green] {result['answer']}

[bold yellow]Retrieved Documents:[/bold yellow] {len(result.get('retrieved_documents', []))}
            """
            
            self.console.print(Panel(panel_content.strip(), title=f"Result {i}"))

