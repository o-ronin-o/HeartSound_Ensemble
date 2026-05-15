"""
Comprehensive evaluation metrics module.

Implements all required metrics for biomedical classification:
- Accuracy, Precision, Recall, F1 (macro/weighted)
- AUROC, AUPRC
- Sensitivity, Specificity
- Confusion matrix
- ECE (Expected Calibration Error)
"""
import numpy as np
import logging
from typing import Dict, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    auc,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    classification_report
)


logger = logging.getLogger(__name__)


class MetricsComputer:
    """Compute comprehensive evaluation metrics."""
    
    @staticmethod
    def compute_classification_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        average: str = 'weighted'
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional, for AUROC/AUPRC)
            average: 'weighted' or 'macro' for F1/precision/recall
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            f'f1_{average}': f1_score(y_true, y_pred, average=average, zero_division=0),
        }
        
        # Macro F1 if not already computed
        if average != 'macro':
            metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Sensitivity and specificity (for binary classification)
        if len(np.unique(y_true)) == 2:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # AUROC and AUPRC (for binary classification with probabilities)
        if y_pred_proba is not None and len(np.unique(y_true)) == 2:
            try:
                if y_pred_proba.ndim > 1:
                    y_pred_proba_binary = y_pred_proba[:, 1]
                else:
                    y_pred_proba_binary = y_pred_proba
                
                metrics['auroc'] = roc_auc_score(y_true, y_pred_proba_binary)
                
                precision_curve, recall_curve, _ = precision_recall_curve(
                    y_true, y_pred_proba_binary
                )
                metrics['auprc'] = auc(recall_curve, precision_curve)
            except Exception as e:
                logger.warning(f"Could not compute AUROC/AUPRC: {e}")
        
        return metrics
    
    @staticmethod
    def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute confusion matrix."""
        return confusion_matrix(y_true, y_pred)
    
    @staticmethod
    def compute_roc_curve(y_true: np.ndarray, y_pred_proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute ROC curve.
        
        Args:
            y_true: True binary labels
            y_pred_proba: Predicted probabilities for positive class
            
        Returns:
            fpr, tpr, thresholds
        """
        if y_pred_proba.ndim > 1:
            y_pred_proba = y_pred_proba[:, 1]
        
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        return fpr, tpr, thresholds
    
    @staticmethod
    def compute_pr_curve(y_true: np.ndarray, y_pred_proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute precision-recall curve.
        
        Args:
            y_true: True binary labels
            y_pred_proba: Predicted probabilities for positive class
            
        Returns:
            precision, recall
        """
        if y_pred_proba.ndim > 1:
            y_pred_proba = y_pred_proba[:, 1]
        
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        return precision, recall
    
    @staticmethod
    def compute_ece(y_true: np.ndarray, y_pred_proba: np.ndarray, n_bins: int = 10) -> float:
        """
        Compute Expected Calibration Error (ECE).
        
        Lower is better. Measures miscalibration.
        
        Args:
            y_true: True binary labels
            y_pred_proba: Predicted probabilities
            n_bins: Number of confidence bins
            
        Returns:
            ECE value
        """
        if y_pred_proba.ndim > 1:
            y_pred_proba = y_pred_proba[:, 1]
        
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        total_samples = len(y_true)
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_pred_proba >= bin_lower) & (y_pred_proba < bin_upper)
            n_in_bin = in_bin.sum()
            
            if n_in_bin > 0:
                accuracy_in_bin = y_pred[in_bin] == y_true[in_bin]
                accuracy_in_bin = accuracy_in_bin.astype(float).mean()
                confidence_in_bin = y_pred_proba[in_bin].mean()
                
                ece += np.abs(accuracy_in_bin - confidence_in_bin) * (n_in_bin / total_samples)
        
        return ece
    
    @staticmethod
    def compute_disagreement_score(predictions_list: list) -> float:
        """
        Compute disagreement score for ensemble.
        
        Measures proportion of samples where not all models agree.
        
        Args:
            predictions_list: List of prediction arrays from different models
            
        Returns:
            Disagreement score (0 = full agreement, 1 = max disagreement)
        """
        predictions_array = np.array(predictions_list)  # (n_models, n_samples)
        
        # Compute disagreement as proportion of samples with non-unanimous predictions
        agreement = np.mean(
            predictions_array == predictions_array[0, :],  # All match first model
            axis=0
        )
        disagreement = 1 - agreement
        
        return float(np.mean(disagreement))
    
    @staticmethod
    def compute_prediction_entropy(y_pred_proba: np.ndarray) -> np.ndarray:
        """
        Compute entropy of predictions.
        
        Higher entropy = higher uncertainty.
        
        Args:
            y_pred_proba: Predicted probabilities (n_samples, n_classes)
            
        Returns:
            Entropy for each sample
        """
        # Clip to avoid log(0)
        proba_clipped = np.clip(y_pred_proba, 1e-15, 1 - 1e-15)
        
        entropy = -np.sum(y_pred_proba * np.log(proba_clipped), axis=1)
        
        # Normalize by maximum entropy
        n_classes = y_pred_proba.shape[1]
        max_entropy = np.log(n_classes)
        entropy_normalized = entropy / max_entropy
        
        return entropy_normalized
    
    @staticmethod
    def compute_margin(y_pred_proba: np.ndarray) -> np.ndarray:
        """
        Compute prediction margin (confidence).
        
        Margin = difference between top two class probabilities.
        Higher margin = higher confidence.
        
        Args:
            y_pred_proba: Predicted probabilities (n_samples, n_classes)
            
        Returns:
            Margin for each sample
        """
        sorted_proba = np.sort(y_pred_proba, axis=1)
        margin = sorted_proba[:, -1] - sorted_proba[:, -2]
        
        return margin


class BootstrapMetrics:
    """Compute bootstrap confidence intervals for metrics."""
    
    @staticmethod
    def bootstrap_metric(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metric_fn,
        n_bootstrap: int = 1000,
        ci: float = 0.95,
        random_state: int = 42
    ) -> Dict[str, float]:
        """
        Compute bootstrap confidence interval for a metric.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels/probabilities
            metric_fn: Function to compute metric
            n_bootstrap: Number of bootstrap samples
            ci: Confidence interval (e.g., 0.95 for 95%)
            random_state: Random seed
            
        Returns:
            Dictionary with 'mean', 'std', 'ci_lower', 'ci_upper'
        """
        np.random.seed(random_state)
        
        bootstrap_scores = []
        n_samples = len(y_true)
        
        for _ in range(n_bootstrap):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            score = metric_fn(y_true[indices], y_pred[indices])
            bootstrap_scores.append(score)
        
        bootstrap_scores = np.array(bootstrap_scores)
        
        alpha = 1 - ci
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        return {
            'mean': float(np.mean(bootstrap_scores)),
            'std': float(np.std(bootstrap_scores)),
            'ci_lower': float(np.percentile(bootstrap_scores, lower_percentile)),
            'ci_upper': float(np.percentile(bootstrap_scores, upper_percentile)),
        }


class CrossValidationMetrics:
    """Aggregate metrics across cross-validation folds."""
    
    @staticmethod
    def aggregate_fold_metrics(fold_metrics: list) -> Dict[str, Dict[str, float]]:
        """
        Aggregate metrics across folds.
        
        Args:
            fold_metrics: List of metric dictionaries from each fold
            
        Returns:
            Dictionary with mean and std for each metric
        """
        # Collect all metric keys
        all_keys = set()
        for metrics in fold_metrics:
            all_keys.update(metrics.keys())
        
        aggregated = {}
        
        for key in sorted(all_keys):
            values = [m[key] for m in fold_metrics if key in m]
            values = np.array(values)
            
            aggregated[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'values': values.tolist()
            }
        
        return aggregated
    
    @staticmethod
    def print_cv_results(aggregated_metrics: Dict) -> str:
        """Format aggregated metrics for display."""
        lines = []
        for metric, stats in sorted(aggregated_metrics.items()):
            line = f"{metric:20s}: {stats['mean']:.4f} ± {stats['std']:.4f}"
            lines.append(line)
        
        return "\n".join(lines)