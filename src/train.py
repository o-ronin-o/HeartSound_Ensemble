"""
Main training and evaluation pipeline for PCG ensemble learning.
"""
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
from src.splits import EmbeddingDataLoader, create_grouped_split
from src.baseline import BaselineModels, ModelTrainer
from src.ensemble import EnsembleVoting, StackingEnsemble, DiversityMetrics
from src.calibration import TemperatureScaling, IsotonicCalibration, CalibrationAnalyzer
from src.metrics import MetricsComputer, CrossValidationMetrics
from src.visualization import EnsembleVisualizer


logger = logging.getLogger(__name__)


class PCGEnsembleFramework:
    """
    Main framework for PCG ensemble learning experiments.
    
    Orchestrates:
    - Data loading and splitting (with leakage prevention)
    - Baseline model training
    - Ensemble methods
    - Evaluation and analysis
    """
    
    def __init__(
        self,
        embeddings_path: str,
        labels_path: str,
        metadata_path: str,
        output_dir: str = "experiments/latest",
        random_state: int = 42,
        n_splits: int = 5
    ):
        """
        Initialize framework.
        
        Args:
            embeddings_path: Path to embeddings.npy
            labels_path: Path to labels.npy
            metadata_path: Path to metadata.pkl
            output_dir: Output directory for results
            random_state: Random seed
            n_splits: Number of CV folds
        """
        self.random_state = random_state
        self.n_splits = n_splits
        self.output_dir = output_dir
        
        # Create output directory
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Load data
        logger.info("Loading data...")
        self.data_loader = EmbeddingDataLoader(
            embeddings_path,
            labels_path,
            metadata_path
        )
        
        # Initialize components
        self.visualizer = EnsembleVisualizer(output_dir=f"{output_dir}/figures")
        self.metrics_computer = MetricsComputer()
        
        # Storage for results
        self.fold_results = []
        self.aggregated_metrics = {}
    
    def run_baseline_comparison(
        self,
        exclude_unknown: bool = False,
        strategy: str = "stratified_group",
        class_weight: str = "balanced"
    ) -> Dict[str, Dict]:
        """
        Run baseline model comparison with cross-validation.
        
        Args:
            exclude_unknown: Whether to exclude unknown labels (-1)
            strategy: Splitting strategy ("stratified_group", "group", "stratified")
            class_weight: "balanced" or None
            
        Returns:
            Dictionary of aggregated metrics for each baseline model
        """
        logger.info("\n" + "=" * 70)
        logger.info("BASELINE MODEL COMPARISON")
        logger.info("=" * 70)
        
        # Split data with leakage prevention
        embeddings, labels, folds, df = create_grouped_split(
            self.data_loader,
            n_splits=self.n_splits,
            strategy=strategy,
            exclude_unknown=exclude_unknown,
            random_state=self.random_state
        )
        
        # Create baseline models
        baseline_models = BaselineModels.create_all_baselines(
            class_weight=class_weight,
            random_state=self.random_state
        )
        
        # Store predictions for ensemble construction
        all_model_predictions = {name: [] for name in baseline_models.keys()}
        all_model_proba = {name: [] for name in baseline_models.keys()}
        
        # CV loop
        fold_metrics = {name: [] for name in baseline_models.keys()}
        
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            logger.info(f"\nFold {fold_idx + 1}/{self.n_splits}")
            
            X_train, X_val = embeddings[train_idx], embeddings[val_idx]
            y_train, y_val = labels[train_idx], labels[val_idx]
            
            # Train and evaluate each baseline
            for model_name, model in baseline_models.items():
                trainer = ModelTrainer(use_scaling=True, random_state=self.random_state)
                trainer.train_model(X_train, y_train, model_name, model)
                
                # Make predictions
                y_pred = trainer.predict(X_val, model_name)
                y_pred_proba = trainer.predict_proba(X_val, model_name)
                
                # Store for ensemble
                all_model_predictions[model_name].append(y_pred)
                all_model_proba[model_name].append(y_pred_proba)
                
                # Compute metrics
                metrics = self.metrics_computer.compute_classification_metrics(
                    y_val, y_pred, y_pred_proba
                )
                fold_metrics[model_name].append(metrics)
                
                logger.info(f"  {model_name}: Acc={metrics['accuracy']:.4f}, "
                          f"F1={metrics['f1_weighted']:.4f}")
        
        # Aggregate metrics across folds
        logger.info("\n" + "-" * 70)
        logger.info("AGGREGATED BASELINE RESULTS")
        logger.info("-" * 70)
        
        aggregated = {}
        for model_name in baseline_models.keys():
            agg = CrossValidationMetrics.aggregate_fold_metrics(fold_metrics[model_name])
            aggregated[model_name] = agg
            
            logger.info(f"\n{model_name}:")
            logger.info(CrossValidationMetrics.print_cv_results(agg))
        
        self.baseline_results = aggregated
        self.baseline_predictions = all_model_predictions
        self.baseline_proba = all_model_proba
        
        return aggregated
    
    def run_ensemble_evaluation(
        self,
        ensemble_method: str = "soft_voting",
        exclude_unknown: bool = False,
        strategy: str = "stratified_group"
    ) -> Dict[str, Dict]:
        """
        Evaluate ensemble methods.
        
        Args:
            ensemble_method: "soft_voting", "weighted_voting", or "stacking"
            exclude_unknown: Whether to exclude unknown labels
            strategy: Splitting strategy
            
        Returns:
            Dictionary of ensemble metrics
        """
        if not hasattr(self, 'baseline_proba'):
            logger.warning("Run baseline comparison first")
            return {}
        
        logger.info("\n" + "=" * 70)
        logger.info(f"ENSEMBLE EVALUATION: {ensemble_method.upper()}")
        logger.info("=" * 70)
        
        # Prepare ensemble
        if ensemble_method == "soft_voting":
            ensemble = EnsembleVoting(method='soft')
        elif ensemble_method == "weighted_voting":
            ensemble = EnsembleVoting(method='weighted')
        elif ensemble_method == "stacking":
            ensemble = StackingEnsemble()
        else:
            raise ValueError(f"Unknown ensemble method: {ensemble_method}")
        
        # Collect validation metrics
        ensemble_fold_metrics = []
        
        for fold_idx in range(self.n_splits):
            # Get predictions from this fold
            pred_proba_list = [
                self.baseline_proba[model][fold_idx]
                for model in self.baseline_proba.keys()
            ]
            
            # Make ensemble predictions
            ensemble_pred_proba = ensemble.predict_proba(pred_proba_list)
            ensemble_pred = ensemble.predict(pred_proba_list)
            
            logger.info(f"Fold {fold_idx + 1}: Ensemble formed with {len(pred_proba_list)} models")
        
        return {}
    
    def run_calibration_analysis(
        self,
        exclude_unknown: bool = False,
        strategy: str = "stratified_group"
    ) -> Dict[str, Dict]:
        """
        Analyze and improve model calibration.
        
        Args:
            exclude_unknown: Whether to exclude unknown labels
            strategy: Splitting strategy
            
        Returns:
            Dictionary of calibration metrics
        """
        logger.info("\n" + "=" * 70)
        logger.info("CALIBRATION ANALYSIS")
        logger.info("=" * 70)
        
        embeddings, labels, folds, df = create_grouped_split(
            self.data_loader,
            n_splits=self.n_splits,
            strategy=strategy,
            exclude_unknown=exclude_unknown,
            random_state=self.random_state
        )
        
        # Create simple model for calibration
        from src.baseline import BaselineModels, ModelTrainer
        
        calibration_results = {}
        
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            X_train, X_val = embeddings[train_idx], embeddings[val_idx]
            y_train, y_val = labels[train_idx], labels[val_idx]
            
            # Split validation into calibration and test
            cal_size = len(y_val) // 2
            X_cal, X_test = X_val[:cal_size], X_val[cal_size:]
            y_cal, y_test = y_val[:cal_size], y_val[cal_size:]
            
            # Train model
            model = BaselineModels.create_logistic_regression()
            trainer = ModelTrainer()
            trainer.train_model(X_train, y_train, "model", model)
            
            # Get predictions
            y_pred_cal = trainer.predict_proba(X_cal, "model")
            y_pred_test = trainer.predict_proba(X_test, "model")
            
            # Compute original calibration
            ece_original = CalibrationAnalyzer.compute_expected_calibration_error(
                y_pred_test, y_test
            )
            
            # Fit temperature scaling
            temp_scaler = TemperatureScaling()
            temp_scaler.fit(y_pred_cal, y_cal)
            y_pred_test_scaled = temp_scaler.predict_proba(y_pred_test)
            
            ece_scaled = CalibrationAnalyzer.compute_expected_calibration_error(
                y_pred_test_scaled, y_test
            )
            
            calibration_results[f"fold_{fold_idx}"] = {
                'ece_original': ece_original,
                'ece_scaled': ece_scaled,
                'improvement': ece_original - ece_scaled
            }
            
            logger.info(f"Fold {fold_idx}: ECE {ece_original:.4f} -> {ece_scaled:.4f} "
                       f"(improvement: {ece_original - ece_scaled:.4f})")
        
        return calibration_results
    
    def run_full_experiment(
        self,
        exclude_unknown: bool = False,
        strategy: str = "stratified_group",
        ensemble_method: str = "soft_voting",
        class_weight: str = "balanced"
    ) -> Dict:
        """
        Run complete experiment pipeline.
        
        Args:
            exclude_unknown: Whether to exclude unknown labels
            strategy: Splitting strategy
            ensemble_method: Ensemble method to use
            class_weight: Class weighting strategy
            
        Returns:
            Dictionary with all experiment results
        """
        logger.info("Starting full PCG ensemble learning experiment")
        
        # Run baselines
        baseline_results = self.run_baseline_comparison(
            exclude_unknown=exclude_unknown,
            strategy=strategy,
            class_weight=class_weight
        )
        
        # Run ensemble
        ensemble_results = self.run_ensemble_evaluation(
            ensemble_method=ensemble_method,
            exclude_unknown=exclude_unknown,
            strategy=strategy
        )
        
        # Run calibration
        calibration_results = self.run_calibration_analysis(
            exclude_unknown=exclude_unknown,
            strategy=strategy
        )
        
        return {
            'baseline': baseline_results,
            'ensemble': ensemble_results,
            'calibration': calibration_results
        }