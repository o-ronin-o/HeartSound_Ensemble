"""
Utility functions for the PCG ensemble framework.
"""
import os
import sys
import json
import pickle
import logging
import random
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Tuple
from datetime import datetime


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def setup_logging(log_dir: str = "logs", experiment_name: str = None) -> logging.Logger:
    """Setup logging configuration."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    if experiment_name is None:
        experiment_name = f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    log_file = os.path.join(log_dir, f"{experiment_name}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_file}")
    return logger


def save_json(data: Dict[str, Any], filepath: str) -> None:
    """Save data to JSON file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: str) -> Dict[str, Any]:
    """Load data from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_pickle(data: Any, filepath: str) -> None:
    """Save data to pickle file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: str) -> Any:
    """Load data from pickle file."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def save_experiment_config(config: Dict[str, Any], output_dir: str) -> None:
    """Save experiment configuration for reproducibility."""
    config_path = os.path.join(output_dir, "experiment_config.yaml")
    import yaml
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def create_experiment_dir(base_dir: str = "experiments") -> str:
    """Create timestamped experiment directory."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = os.path.join(base_dir, f"exp_{timestamp}")
    Path(exp_dir).mkdir(parents=True, exist_ok=True)
    return exp_dir


def print_section(title: str, logger: logging.Logger = None) -> None:
    """Print a formatted section header."""
    separator = "=" * 70
    message = f"\n{separator}\n{title}\n{separator}\n"
    if logger:
        logger.info(message)
    else:
        print(message)


def get_system_info() -> Dict[str, str]:
    """Get system information for reproducibility documentation."""
    import platform
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }
    try:
        import sklearn
        info["sklearn_version"] = sklearn.__version__
    except:
        pass
    try:
        import xgboost
        info["xgboost_version"] = xgboost.__version__
    except:
        pass
    return info