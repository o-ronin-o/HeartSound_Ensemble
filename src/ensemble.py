"""
Ensemble learning methods.

Implements:
- Soft voting
- Weighted voting
- Optional stacking
- Diversity metrics
"""
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from scipy.stats import entropy


logger = logging.getLogger(__name__)


class EnsembleVoting:
    """Soft and weighted voting ensemble methods."""
    
    def __init__(self, method: str = 'soft', weights: Optional[np.ndarray] = None):
        """
        Initialize ensemble.
        
        Args:
            method: 'soft' or 'weighted'
            weights: Model weights (for weighted voting)
        """
        self.method = method
        self.weights = weights
        self.n_models = None
    
    def fit(self, predictions_proba: List[np.ndarray], y_true: np.ndarray) -> None:
        """
        Fit ensemble (for weighted voting, learn optimal weights).
        
        Args:
            predictions_proba: List of probability predictions from each model
            y_true: True labels
        """
        self.n_models = len(predictions_proba)
        
        if self.method == 'weighted' and self.weights is None:
            self._learn_weights(predictions_proba, y_true)
    
    def predict_proba(self, predictions_proba: List[np.ndarray]) -> np.ndarray:
        """
        Combine probability predictions.
        
        Args:
            predictions_proba: List of probability predictions from each model
            
        Returns:
            Ensemble probability predictions
        """
        if self.method == 'soft':
            return self._soft_voting(predictions_proba)
        elif self.method == 'weighted':
            return self._weighted_voting(predictions_proba)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def predict(self, predictions_proba: List[np.ndarray]) -> np.ndarray:
        """
        Make ensemble predictions.
        
        Args:
            predictions_proba: List of probability predictions from each model
            
        Returns:
            Ensemble class predictions
        """
        ensemble_proba = self.predict_proba(predictions_proba)
        return np.argmax(ensemble_proba, axis=1)
    
    def _soft_voting(self, predictions_proba: List[np.ndarray]) -> np.ndarray:
        """Average probability predictions."""
        stacked = np.stack(predictions_proba, axis=0)  # (n_models, n_samples, n_classes)
        ensemble_proba = np.mean(stacked, axis=0)
        return ensemble_proba
    
    def _weighted_voting(self, predictions_proba: List[np.ndarray]) -> np.ndarray:
        """Weighted average of probability predictions."""
        if self.weights is None:
            self.weights = np.ones(len(predictions_proba)) / len(predictions_proba)
        
        ensemble_proba = np.zeros_like(predictions_proba[0], dtype=float)
        
        for pred, weight in zip(predictions_proba, self.weights):
            ensemble_proba += weight * pred
        
        ensemble_proba /= np.sum(self.weights)
        
        return ensemble_proba
    
    def _learn_weights(self, predictions_proba: List[np.ndarray], y_true: np.ndarray) -> None:
        """
        Learn model weights using logistic regression.
        
        Each class probability from each model is a feature.
        """
        # Create feature matrix: concatenate all probability predictions
        X_ensemble = np.hstack(predictions_proba)  # (n_samples, n_models * n_classes)
        
        # Fit logistic regression to learn weights
        lr = LogisticRegression(max_iter=1000, class_weight='balanced')
        lr.fit(X_ensemble, y_true)
        
        # Extract weights for each model's probability output
        n_models = len(predictions_proba)
        n_classes = predictions_proba[0].shape[1]
        
        # Normalize weights to sum to 1
        weights = np.ones(n_models)
        for i in range(n_models):
            # Use mean absolute coefficient for this model
            start_idx = i * n_classes
            end_idx = (i + 1) * n_classes
            weights[i] = np.mean(np.abs(lr.coef_[0, start_idx:end_idx]))
        
        self.weights = weights / np.sum(weights)
        
        logger.info(f"Learned ensemble weights: {self.weights}")


class StackingEnsemble:
    """
    Stacking ensemble with meta-learner.
    
    IMPORTANT: Prevents leakage by using out-of-fold (OOF) predictions
    for training the meta-learner.
    """
    
    def __init__(
        self,
        meta_learner=None,
        use_oof: bool = True
    ):
        """
        Initialize stacking ensemble.
        
        Args:
            meta_learner: Meta-learner model (default: Logistic Regression)
            use_oof: Use out-of-fold predictions (prevents leakage)
        """
        self.meta_learner = meta_learner or LogisticRegression(
            max_iter=1000,
            class_weight='balanced'
        )
        self.use_oof = use_oof
        self.base_models = {}
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        base_predictions: np.ndarray
    ) -> None:
        """
        Fit meta-learner on base model outputs.
        
        CRITICAL: base_predictions should be OUT-OF-FOLD predictions
        to prevent leakage.
        
        Args:
            X: Original features (not used, kept for consistency)
            y: True labels
            base_predictions: Shape (n_samples, n_base_models * n_classes)
                             Typically from cross-validation
        """
        logger.info(f"Training meta-learner on {base_predictions.shape[1]} features")
        self.meta_learner.fit(base_predictions, y)
        logger.info("Meta-learner trained")
    
    def predict(self, base_predictions: np.ndarray) -> np.ndarray:
        """
        Make predictions using meta-learner.
        
        Args:
            base_predictions: Base model predictions
            
        Returns:
            Meta-learner predictions
        """
        return self.meta_learner.predict(base_predictions)
    
    def predict_proba(self, base_predictions: np.ndarray) -> np.ndarray:
        """
        Make probability predictions using meta-learner.
        
        Args:
            base_predictions: Base model predictions
            
        Returns:
            Meta-learner probability predictions
        """
        if hasattr(self.meta_learner, 'predict_proba'):
            return self.meta_learner.predict_proba(base_predictions)
        else:
            # Fallback for models without predict_proba
            preds = self.meta_learner.predict(base_predictions)
            return np.column_stack([
                preds == 0,
                preds == 1
            ]).astype(float)


class DiversityMetrics:
    """Compute ensemble diversity metrics."""
    
    @staticmethod
    def compute_q_statistic(
        predictions_1: np.ndarray,
        predictions_2: np.ndarray,
        y_true: np.ndarray
    ) -> float:
        """
        Compute Q-statistic for pairwise diversity.
        
        Q ranges from -1 (always opposite) to 1 (always same).
        Negative Q indicates complementary errors.
        
        Args:
            predictions_1: Predictions from model 1
            predictions_2: Predictions from model 2
            y_true: True labels
            
        Returns:
            Q-statistic value
        """
        correct_1 = predictions_1 == y_true
        correct_2 = predictions_2 == y_true
        
        both_correct = np.sum(correct_1 & correct_2)
        both_wrong = np.sum(~correct_1 & ~correct_2)
        one_correct = np.sum(correct_1 ^ correct_2)
        
        n = len(y_true)
        
        if one_correct == 0:
            return 0.0
        
        q = (both_correct * both_wrong - one_correct ** 2) / (n ** 2)
        
        return float(q)
    
    @staticmethod
    def compute_disagreement(predictions_list: List[np.ndarray]) -> float:
        """
        Compute disagreement score.
        
        Proportion of samples where models disagree.
        Higher disagreement may indicate diversity but also potential instability.
        
        Args:
            predictions_list: List of prediction arrays
            
        Returns:
            Disagreement score (0 to 1)
        """
        predictions_array = np.array(predictions_list)
        
        # Compute how many models agree with the most common prediction
        mode_pred = np.argmax(np.apply_along_axis(
            lambda x: np.bincount(x, minlength=2),
            axis=0,
            arr=predictions_array.T
        ), axis=0)
        
        disagreements = np.sum(predictions_array != mode_pred, axis=0)
        disagreement_score = np.mean(disagreements / len(predictions_list))
        
        return float(disagreement_score)
    
    @staticmethod
    def compute_prediction_correlation(
        predictions_proba_1: np.ndarray,
        predictions_proba_2: np.ndarray
    ) -> float:
        """
        Compute Pearson correlation between model confidence outputs.
        
        Measures how similar two models' confidence distributions are.
        Lower correlation indicates more diversity.
        
        Args:
            predictions_proba_1: Probability predictions from model 1
            predictions_proba_2: Probability predictions from model 2
            
        Returns:
            Correlation coefficient
        """
        # Flatten probabilities for positive class
        if predictions_proba_1.ndim > 1:
            proba_1 = predictions_proba_1[:, 1]
        else:
            proba_1 = predictions_proba_1
        
        if predictions_proba_2.ndim > 1:
            proba_2 = predictions_proba_2[:, 1]
        else:
            proba_2 = predictions_proba_2
        
        correlation = np.corrcoef(proba_1, proba_2)[0, 1]
        
        return float(np.nan_to_num(correlation))
    
    @staticmethod
    def compute_ensemble_diversity_report(
        predictions_list: List[np.ndarray],
        predictions_proba_list: List[np.ndarray],
        y_true: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute comprehensive diversity metrics.
        
        Args:
            predictions_list: List of hard predictions
            predictions_proba_list: List of soft predictions
            y_true: True labels
            
        Returns:
            Dictionary of diversity metrics
        """
        n_models = len(predictions_list)
        
        report = {
            'disagreement': DiversityMetrics.compute_disagreement(predictions_list),
        }
        
        # Pairwise metrics
        q_stats = []
        correlations = []
        
        for i in range(n_models):
            for j in range(i + 1, n_models):
                q = DiversityMetrics.compute_q_statistic(
                    predictions_list[i],
                    predictions_list[j],
                    y_true
                )
                q_stats.append(q)
                
                corr = DiversityMetrics.compute_prediction_correlation(
                    predictions_proba_list[i],
                    predictions_proba_list[j]
                )
                correlations.append(corr)
        
        if q_stats:
            report['q_statistic_mean'] = float(np.mean(q_stats))
            report['q_statistic_std'] = float(np.std(q_stats))
        
        if correlations:
            report['prediction_correlation_mean'] = float(np.mean(correlations))
            report['prediction_correlation_std'] = float(np.std(correlations))
        
        return report