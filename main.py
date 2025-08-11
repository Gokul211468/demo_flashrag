import argparse
import json
import os
from typing import Dict, Any
from src.cli.interactive_cli import InteractiveCLI
from src.cli.config_manager import ConfigManager
from src.utils.logger import setup_logger

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="RAG Toolkit - Retrieval Augmented Generation System")
    
    # Mode selection
    parser.add_argument(
        '--mode', 
        choices=['interactive', 'config', 'run'], 
        default='interactive',
        help='Run mode: interactive (guided setup), config (use config file), run (direct execution)'
    )
    
    # Configuration options
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--corpus', type=str, help='Path to document corpus')
    parser.add_argument('--queries', type=str, help='Path to queries file')
    parser.add_argument('--output', type=str, default='outputs/', help='Output directory')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose logging')
    
    # Quick run options
    parser.add_argument('--pipeline', type=str, choices=['sequential', 'iterative', 'conditional'], help='Pipeline type')
    parser.add_argument('--retriever', type=str, choices=['dense', 'sparse', 'hybrid'], help='Retriever type')
    parser.add_argument('--generator', type=str, choices=['huggingface', 'openai', 'anthropic'], help='Generator type')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logger(verbose=args.verbose)
    logger.info("Starting RAG Toolkit...")
    
    # Initialize CLI
    cli = InteractiveCLI()
    
    try:
        if args.mode == 'interactive':
            # Interactive mode - guided configuration
            logger.info("Running in interactive mode")
            cli.run_interactive_setup()
            
        elif args.mode == 'config':
            # Config file mode
            if not args.config:
                logger.error("Config file path required for config mode")
                return
            logger.info(f"Running with config file: {args.config}")
            cli.run_from_config(args.config)
            
        elif args.mode == 'run':
            # Direct run mode
            if not all([args.corpus, args.queries]):
                logger.error("Corpus and queries paths required for run mode")
                return
            
            # Create quick config
            quick_config = {
                'pipeline': args.pipeline or 'sequential',
                'retriever': args.retriever or 'dense',
                'generator': args.generator or 'huggingface',
                'corpus_path': args.corpus,
                'queries_path': args.queries,
                'output_path': args.output
            }
            
            logger.info("Running with quick configuration")
            cli.run_with_config(quick_config)
            
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error occurred: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()