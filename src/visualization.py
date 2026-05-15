"""
Visualization tools for ensemble learning analysis.

Includes:
- ROC curves
- Precision-recall curves
- Confusion matrices
- Calibration plots
- Embedding visualization
- Error analysis plots
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Dict, Tuple, Optional, List
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.decomposition import PCA
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False


logger = logging.getLogger(__name__)


class EnsembleVisualizer:
    """Visualization tools for ensemble analysis."""
    
    def __init__(self, output_dir: str = "figures", figsize: Tuple[int, int] = (10, 8)):
        self.output_dir = output_dir
        self.figsize = figsize
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        sns.set_palette("husl")
    
    def plot_roc_curves(
        self,
        y_true: np.ndarray,
        predictions_proba_dict: Dict[str, np.ndarray],
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot ROC curves for multiple models.
        
        Args:
            y_true: True binary labels
            predictions_proba_dict: Dictionary mapping model names to probability predictions
            save_path: Path to save figure
        """
        plt.figure(figsize=self.figsize)
        
        for model_name, y_pred_proba in predictions_proba_dict.items():
            if y_pred_proba.ndim > 1:
                y_pred_proba = y_pred_proba[:, 1]
            
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})', lw=2)
        
        plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save_path is None:
            save_path = f"{self.output_dir}/roc_curves.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved ROC curves to {save_path}")
        plt.close()
    
    def plot_pr_curves(
        self,
        y_true: np.ndarray,
        predictions_proba_dict: Dict[str, np.ndarray],
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot precision-recall curves for multiple models.
        
        Args:
            y_true: True binary labels
            predictions_proba_dict: Dictionary mapping model names to probability predictions
            save_path: Path to save figure
        """
        plt.figure(figsize=self.figsize)
        
        for model_name, y_pred_proba in predictions_proba_dict.items():
            if y_pred_proba.ndim > 1:
                y_pred_proba = y_pred_proba[:, 1]
            
            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
            pr_auc = auc(recall, precision)
            
            plt.plot(recall, precision, label=f'{model_name} (AUC = {pr_auc:.3f})', lw=2)
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        
        if save_path is None:
            save_path = f"{self.output_dir}/pr_curves.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved PR curves to {save_path}")
        plt.close()
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot confusion matrix heatmap.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name for title
            save_path: Path to save figure
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                   xticklabels=['Normal', 'Abnormal'],
                   yticklabels=['Normal', 'Abnormal'])
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        
        if save_path is None:
            save_path = f"{self.output_dir}/confusion_matrix_{model_name}.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {save_path}")
        plt.close()
    
    def plot_calibration_curve(
        self,
        mean_confidence: np.ndarray,
        mean_accuracy: np.ndarray,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot calibration curve (reliability diagram).
        
        Perfect calibration follows the diagonal.
        
        Args:
            mean_confidence: Mean confidence in each bin
            mean_accuracy: Mean accuracy in each bin
            model_name: Name for title
            save_path: Path to save figure
        """
        plt.figure(figsize=(8, 6))
        
        # Perfect calibration line
        plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', lw=2)
        
        # Model calibration
        plt.plot(mean_confidence, mean_accuracy, 'o-', label=model_name, lw=2, markersize=8)
        
        plt.xlabel('Mean Predicted Confidence', fontsize=12)
        plt.ylabel('Fraction of Positives', fontsize=12)
        plt.title(f'Calibration Plot - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        
        if save_path is None:
            save_path = f"{self.output_dir}/calibration_{model_name}.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved calibration plot to {save_path}")
        plt.close()
    
    def plot_metric_comparison(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        metrics_to_plot: List[str] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot comparison of metrics across models.
        
        Args:
            metrics_dict: Dictionary mapping model names to metric dictionaries
            metrics_to_plot: List of metric names to include
            save_path: Path to save figure
        """
        if metrics_to_plot is None:
            metrics_to_plot = ['accuracy', 'f1_weighted', 'auroc', 'auprc']
        
        # Filter to available metrics
        available_metrics = set()
        for model_metrics in metrics_dict.values():
            available_metrics.update(model_metrics.keys())
        
        metrics_to_plot = [m for m in metrics_to_plot if m in available_metrics]
        
        # Prepare data
        data = []
        for metric in metrics_to_plot:
            for model_name, model_metrics in metrics_dict.items():
                if metric in model_metrics:
                    value = model_metrics[metric]
                    if isinstance(value, dict):
                        value = value.get('mean', value)
                    data.append({'Model': model_name, 'Metric': metric, 'Value': value})
        
        if not data:
            logger.warning("No metrics available for plotting")
            return
        
        import pandas as pd
        df = pd.DataFrame(data)
        
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x='Metric', y='Value', hue='Model')
        plt.ylabel('Score', fontsize=12)
        plt.title('Metric Comparison Across Models', fontsize=14, fontweight='bold')
        plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.ylim([0, 1])
        plt.grid(True, alpha=0.3, axis='y')
        
        if save_path is None:
            save_path = f"{self.output_dir}/metric_comparison.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved metric comparison to {save_path}")
        plt.close()
    
    def plot_embedding_visualization(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        method: str = 'pca',
        save_path: Optional[str] = None
    ) -> None:
        """
        Visualize embeddings using dimensionality reduction.
        
        Args:
            embeddings: Embedding matrix (n_samples, n_features)
            labels: Class labels
            method: 'pca' or 'umap'
            save_path: Path to save figure
        """
        if method == 'pca':
            reducer = PCA(n_components=2)
            reduced = reducer.fit_transform(embeddings)
            title = 'PCA Visualization'
        elif method == 'umap':
            if not UMAP_AVAILABLE:
                logger.warning("UMAP not installed, falling back to PCA")
                return self.plot_embedding_visualization(embeddings, labels, 'pca', save_path)
            
            reducer = umap.UMAP(n_components=2, random_state=42, n_jobs=-1)
            reduced = reducer.fit_transform(embeddings)
            title = 'UMAP Visualization'
        else:
            raise ValueError(f"Unknown method: {method}")
        
        plt.figure(figsize=(10, 8))
        
        unique_labels = np.unique(labels)
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        
        for label, color in zip(unique_labels, colors):
            mask = labels == label
            label_str = 'Normal' if label == 0 else 'Abnormal' if label == 1 else f'Class {label}'
            plt.scatter(reduced[mask, 0], reduced[mask, 1], alpha=0.6, 
                       label=label_str, s=50, color=color)
        
        plt.xlabel(f'{method.upper()} 1', fontsize=12)
        plt.ylabel(f'{method.upper()} 2', fontsize=12)
        plt.title(f'{title} of Embeddings', fontsize=14, fontweight='bold')
        plt.legend(title='Class')
        plt.grid(True, alpha=0.3)
        
        if save_path is None:
            save_path = f"{self.output_dir}/embeddings_{method}.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved embedding visualization to {save_path}")
        plt.close()
    
    def plot_prediction_confidence_distribution(
        self,
        y_pred_proba: np.ndarray,
        y_true: np.ndarray,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot distribution of prediction confidence by true class.
        
        Args:
            y_pred_proba: Predicted probabilities
            y_true: True labels
            model_name: Name for title
            save_path: Path to save figure
        """
        if y_pred_proba.ndim > 1:
            y_pred_proba = np.max(y_pred_proba, axis=1)
        
        plt.figure(figsize=(10, 6))
        
        for label in np.unique(y_true):
            mask = y_true == label
            label_str = 'Normal' if label == 0 else 'Abnormal'
            plt.hist(y_pred_proba[mask], bins=30, alpha=0.6, label=label_str)
        
        plt.xlabel('Predicted Confidence', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title(f'Confidence Distribution - {model_name}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        if save_path is None:
            save_path = f"{self.output_dir}/confidence_distribution_{model_name}.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved confidence distribution to {save_path}")
        plt.close()