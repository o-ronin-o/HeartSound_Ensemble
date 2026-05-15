"""
PCG Ensemble Learning Framework

A research-oriented framework for ensemble learning on phonocardiogram 
embeddings using precomputed TS2Vec representations.
"""

__version__ = "1.0.0"
__author__ = "PCG Ensemble Team"

from src.splits import EmbeddingDataLoader, LeakagePreventionSplitter, create_grouped_split
from src.baseline import BaselineModels, ModelTrainer
from src.ensemble import EnsembleVoting, StackingEnsemble, DiversityMetrics
from src.calibration import TemperatureScaling, IsotonicCalibration, CalibrationAnalyzer
from src.metrics import MetricsComputer, CrossValidationMetrics, BootstrapMetrics
from src.train import PCGEnsembleFramework
from src.visualization import EnsembleVisualizer

__all__ = [
    'EmbeddingDataLoader',
    'LeakagePreventionSplitter',
    'create_grouped_split',
    'BaselineModels',
    'ModelTrainer',
    'EnsembleVoting',
    'StackingEnsemble',
    'DiversityMetrics',
    'TemperatureScaling',
    'IsotonicCalibration',
    'CalibrationAnalyzer',
    'MetricsComputer',
    'CrossValidationMetrics',
    'BootstrapMetrics',
    'PCGEnsembleFramework',
    'EnsembleVisualizer',
]