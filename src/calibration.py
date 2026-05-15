"""
Calibration methods for improving prediction reliability.

Implements:
- Temperature scaling
- Isotonic regression
- Calibration curve plotting
"""
import numpy as np
import logging
from typing import Dict, Tuple, Optional
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss


logger = logging.getLogger(__name__)


class TemperatureScaling:
    """
    Temperature scaling calibration.
    
    Learns a temperature parameter T that minimizes negative log-likelihood.
    """
    
    def __init__(self):
        self.temperature = 1.0
        self.fitted = False
    
    def fit(self, y_pred_proba: np.ndarray, y_true: np.ndarray) -> None:
        """
        Fit temperature parameter on validation set.
        
        CRITICAL: Use a separate validation set, not training data.
        
        Args:
            y_pred_proba: Predicted probabilities
            y_true: True labels
        """
        def negative_log_likelihood(T):
            """Compute NLL for temperature T."""
            T = max(T[0], 1e-6)  # Prevent division by zero
            
            scaled_proba = self._scale_proba(y_pred_proba, T)
            
            # Clip to prevent log(0)
            scaled_proba = np.clip(scaled_proba, 1e-15, 1 - 1e-15)
            
            nll = 0
            for i, y_true_i in enumerate(y_true):
                nll -= np.log(scaled_proba[i, int(y_true_i)])
            
            return nll / len(y_true)
        
        # Optimize temperature
        result = minimize(
            negative_log_likelihood,
            x0=np.array([1.0]),
            method='Nelder-Mead',
            options={'xatol': 1e-4, 'fatol': 1e-4}
        )
        
        self.temperature = float(result.x[0])
        self.fitted = True
        
        logger.info(f"Temperature scaling fitted: T = {self.temperature:.4f}")
    
    def predict_proba(self, y_pred_proba: np.ndarray) -> np.ndarray:
        """
        Apply temperature scaling to probabilities.
        
        Args:
            y_pred_proba: Original predicted probabilities
            
        Returns:
            Calibrated probabilities
        """
        if not self.fitted:
            logger.warning("Temperature scaling not fitted, returning original probabilities")
            return y_pred_proba
        
        return self._scale_proba(y_pred_proba, self.temperature)
    
    @staticmethod
    def _scale_proba(y_pred_proba: np.ndarray, T: float) -> np.ndarray:
        """Scale probabilities by temperature."""
        scaled = np.exp(np.log(y_pred_proba + 1e-15) / T)
        # Normalize
        scaled = scaled / np.sum(scaled, axis=1, keepdims=True)
        return scaled


class IsotonicCalibration:
    """
    Isotonic regression calibration.
    
    Learns a monotonic mapping from predicted to true probabilities.
    More flexible than temperature scaling.
    """
    
    def __init__(self, y_min: float = 0.0, y_max: float = 1.0):
        self.iso_regs = {}  # One per class
        self.fitted = False
        self.y_min = y_min
        self.y_max = y_max
    
    def fit(self, y_pred_proba: np.ndarray, y_true: np.ndarray) -> None:
        """
        Fit isotonic regression for each class.
        
        CRITICAL: Use a separate validation set, not training data.
        
        Args:
            y_pred_proba: Predicted probabilities (n_samples, n_classes)
            y_true: True labels
        """
        n_classes = y_pred_proba.shape[1]
        
        for class_idx in range(n_classes):
            # For each class, fit isotonic regression on confidence for that class
            # Target: 1 if true label == class_idx, else 0
            target = (y_true == class_idx).astype(int)
            confidence = y_pred_proba[:, class_idx]
            
            iso_reg = IsotonicRegression(
                y_min=self.y_min,
                y_max=self.y_max,
                out_of_bounds='clip'
            )
            iso_reg.fit(confidence, target)
            
            self.iso_regs[class_idx] = iso_reg
        
        self.fitted = True
        logger.info(f"Isotonic calibration fitted for {n_classes} classes")
    
    def predict_proba(self, y_pred_proba: np.ndarray) -> np.ndarray:
        """
        Apply isotonic calibration to probabilities.
        
        Args:
            y_pred_proba: Original predicted probabilities
            
        Returns:
            Calibrated probabilities
        """
        if not self.fitted:
            logger.warning("Isotonic calibration not fitted, returning original probabilities")
            return y_pred_proba
        
        n_classes = y_pred_proba.shape[1]
        calibrated = np.zeros_like(y_pred_proba)
        
        for class_idx in range(n_classes):
            if class_idx in self.iso_regs:
                calibrated[:, class_idx] = self.iso_regs[class_idx].predict(
                    y_pred_proba[:, class_idx]
                )
            else:
                calibrated[:, class_idx] = y_pred_proba[:, class_idx]
        
        # Normalize to sum to 1
        calibrated = calibrated / np.sum(calibrated, axis=1, keepdims=True)
        
        return calibrated


class CalibrationAnalyzer:
    """Analyze and visualize calibration quality."""
    
    @staticmethod
    def compute_expected_calibration_error(
        y_pred_proba: np.ndarray,
        y_true: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """
        Compute Expected Calibration Error (ECE).
        
        Measures average difference between confidence and accuracy.
        Lower ECE indicates better calibration.
        
        Args:
            y_pred_proba: Predicted probabilities
            y_true: True labels
            n_bins: Number of confidence bins
            
        Returns:
            ECE value
        """
        if y_pred_proba.ndim > 1:
            y_pred_proba_pos = np.max(y_pred_proba, axis=1)
            y_pred = np.argmax(y_pred_proba, axis=1)
        else:
            y_pred_proba_pos = y_pred_proba
            y_pred = (y_pred_proba >= 0.5).astype(int)
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        total_samples = len(y_true)
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_pred_proba_pos >= bin_lower) & (y_pred_proba_pos < bin_upper)
            n_in_bin = in_bin.sum()
            
            if n_in_bin > 0:
                accuracy = (y_pred[in_bin] == y_true[in_bin]).mean()
                confidence = y_pred_proba_pos[in_bin].mean()
                
                ece += np.abs(accuracy - confidence) * (n_in_bin / total_samples)
        
        return ece
    
    @staticmethod
    def compute_max_calibration_error(
        y_pred_proba: np.ndarray,
        y_true: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """
        Compute Maximum Calibration Error (MCE).
        
        Maximum difference between confidence and accuracy across bins.
        
        Args:
            y_pred_proba: Predicted probabilities
            y_true: True labels
            n_bins: Number of confidence bins
            
        Returns:
            MCE value
        """
        if y_pred_proba.ndim > 1:
            y_pred_proba_pos = np.max(y_pred_proba, axis=1)
            y_pred = np.argmax(y_pred_proba, axis=1)
        else:
            y_pred_proba_pos = y_pred_proba
            y_pred = (y_pred_proba >= 0.5).astype(int)
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        max_error = 0
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_pred_proba_pos >= bin_lower) & (y_pred_proba_pos < bin_upper)
            
            if in_bin.sum() > 0:
                accuracy = (y_pred[in_bin] == y_true[in_bin]).mean()
                confidence = y_pred_proba_pos[in_bin].mean()
                
                error = np.abs(accuracy - confidence)
                max_error = max(max_error, error)
        
        return max_error
    
    @staticmethod
    def compute_brier_score(
        y_pred_proba: np.ndarray,
        y_true: np.ndarray
    ) -> float:
        """
        Compute Brier Score.
        
        Mean squared difference between predicted and true probabilities.
        Lower is better.
        
        Args:
            y_pred_proba: Predicted probabilities
            y_true: True labels
            
        Returns:
            Brier score
        """
        return brier_score_loss(y_true, y_pred_proba)
    
    @staticmethod
    def get_calibration_curve(
        y_pred_proba: np.ndarray,
        y_true: np.ndarray,
        n_bins: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute calibration curve points.
        
        Returns mean confidence and accuracy in each bin.
        Perfect calibration follows the diagonal.
        
        Args:
            y_pred_proba: Predicted probabilities
            y_true: True labels
            n_bins: Number of bins
            
        Returns:
            mean_confidence, mean_accuracy, bin_sizes
        """
        if y_pred_proba.ndim > 1:
            y_pred_proba_pos = np.max(y_pred_proba, axis=1)
            y_pred = np.argmax(y_pred_proba, axis=1)
        else:
            y_pred_proba_pos = y_pred_proba
            y_pred = (y_pred_proba >= 0.5).astype(int)
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        mean_confidence = []
        mean_accuracy = []
        bin_sizes = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_pred_proba_pos >= bin_lower) & (y_pred_proba_pos < bin_upper)
            n_in_bin = in_bin.sum()
            
            if n_in_bin > 0:
                mean_confidence.append(y_pred_proba_pos[in_bin].mean())
                mean_accuracy.append((y_pred[in_bin] == y_true[in_bin]).mean())
                bin_sizes.append(n_in_bin)
        
        return (
            np.array(mean_confidence),
            np.array(mean_accuracy),
            np.array(bin_sizes)
        )