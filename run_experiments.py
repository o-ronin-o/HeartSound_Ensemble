"""
Main experiment runner for PCG ensemble learning framework.

Usage:
    python run_experiments.py --config configs/default_config.yaml
    python run_experiments.py --config configs/custom_config.yaml --output-dir experiments/custom_run
"""
import os
import sys
import argparse
import yaml
import json
import logging
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.utils import (
    setup_logging,
    set_seed,
    create_experiment_dir,
    save_json,
    save_experiment_config,
    get_system_info,
    print_section
)
from src.train import PCGEnsembleFramework


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(args):
    """Main experiment runner."""
    
    # Setup experiment directory
    if args.output_dir:
        exp_dir = args.output_dir
    else:
        exp_dir = create_experiment_dir(base_dir=args.base_dir)
    
    Path(exp_dir).mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(
        log_dir=os.path.join(exp_dir, "logs"),
        experiment_name="experiment"
    )
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    # Save configuration
    save_experiment_config(config, exp_dir)
    logger.info(f"Configuration saved to {exp_dir}/experiment_config.yaml")
    
    # Set random seed
    random_state = config.get('data', {}).get('random_state', 42)
    set_seed(random_state)
    logger.info(f"Random seed set to {random_state}")
    
    # Log system information
    logger.info("\n" + "=" * 70)
    logger.info("SYSTEM INFORMATION")
    logger.info("=" * 70)
    sys_info = get_system_info()
    for key, value in sys_info.items():
        logger.info(f"{key}: {value}")
    
    # Initialize framework
    logger.info("\n" + "=" * 70)
    logger.info("INITIALIZING PCG ENSEMBLE FRAMEWORK")
    logger.info("=" * 70)
    
    try:
        framework = PCGEnsembleFramework(
            embeddings_path=config['data']['embeddings_path'],
            labels_path=config['data']['labels_path'],
            metadata_path=config['data']['metadata_path'],
            output_dir=exp_dir,
            random_state=random_state,
            n_splits=config['data']['n_splits']
        )
        logger.info("Framework initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize framework: {e}")
        return False
    
    # Run full experiment
    logger.info("\n" + "=" * 70)
    logger.info("RUNNING EXPERIMENT")
    logger.info("=" * 70)
    
    try:
        results = framework.run_full_experiment(
            exclude_unknown=config['data'].get('exclude_unknown', False),
            strategy=config['data'].get('split_strategy', 'stratified_group'),
            ensemble_method=config['ensemble']['methods'][0],
            class_weight=config['imbalance'].get('class_weight', 'balanced')
        )
        
        logger.info("\n" + "=" * 70)
        logger.info("EXPERIMENT COMPLETED SUCCESSFULLY")
        logger.info("=" * 70)
        
        # Save results
        results_path = os.path.join(exp_dir, "results.json")
        # Convert numpy types to Python types for JSON serialization
        def convert_to_serializable(obj):
            if hasattr(obj, 'item'):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(v) for v in obj]
            else:
                return obj
        
        results_serializable = convert_to_serializable(results)
        save_json(results_serializable, results_path)
        logger.info(f"Results saved to {results_path}")
        
        # Print summary
        print_section("EXPERIMENT SUMMARY", logger)
        logger.info(f"Output directory: {exp_dir}")
        logger.info(f"Configuration: {args.config}")
        logger.info(f"Results: {results_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}", exc_info=True)
        return False


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="PCG Ensemble Learning Framework - Main Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  python run_experiments.py
  
  # Run with custom configuration
  python run_experiments.py --config configs/custom_config.yaml
  
  # Run with custom output directory
  python run_experiments.py --output-dir experiments/my_experiment
        """
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to configuration YAML file"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: auto-generated timestamp)"
    )
    
    parser.add_argument(
        "--base-dir",
        type=str,
        default="experiments",
        help="Base directory for experiments (if output-dir not specified)"
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    
    # Check if config exists
    if not os.path.exists(args.config):
        print(f"Error: Configuration file not found: {args.config}")
        sys.exit(1)
    
    # Run experiment
    success = main(args)
    
    sys.exit(0 if success else 1)