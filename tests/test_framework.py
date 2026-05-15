"""
Test suite for PCG Ensemble Learning Framework.

Critical tests for:
- Leakage prevention
- Data integrity
- Metric computation
- Model training
"""
import numpy as np
import pytest
import tempfile
import os
from pathlib import Path


class TestLeakagePreventionSplitter:
    """Tests for data leakage prevention."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        
        n_samples = 100
        n_features = 64
        n_groups = 10
        
        embeddings = np.random.randn(n_samples, n_features)
        labels = np.random.randint(0, 2, n_samples)
        groups = np.repeat(np.arange(n_groups), n_samples // n_groups)
        
        return embeddings, labels, groups
    
    def test_stratified_group_kfold_no_leakage(self, sample_data):
        """Test that StratifiedGroupKFold prevents leakage."""
        from src.splits import LeakagePreventionSplitter
        
        embeddings, labels, groups = sample_data
        splitter = LeakagePreventionSplitter(random_state=42)
        
        folds = splitter.stratified_group_kfold(
            embeddings, labels, groups, 
            n_splits=5, 
            validate_leakage=True
        )
        
        # Verify no leakage occurred
        for train_idx, val_idx in folds:
            train_groups = set(groups[train_idx])
            val_groups = set(groups[val_idx])
            overlap = train_groups & val_groups
            
            assert len(overlap) == 0, f"Leakage detected: {overlap}"
    
    def test_group_kfold_no_leakage(self, sample_data):
        """Test that GroupKFold prevents leakage."""
        from src.splits import LeakagePreventionSplitter
        
        embeddings, labels, groups = sample_data
        splitter = LeakagePreventionSplitter(random_state=42)
        
        folds = splitter.group_kfold(
            embeddings, labels, groups, 
            n_splits=5, 
            validate_leakage=True
        )
        
        # Verify no leakage occurred
        for train_idx, val_idx in folds:
            train_groups = set(groups[train_idx])
            val_groups = set(groups[val_idx])
            overlap = train_groups & val_groups
            
            assert len(overlap) == 0, f"Leakage detected: {overlap}"
    
    def test_fold_coverage(self, sample_data):
        """Test that all samples are covered exactly once across folds."""
        from src.splits import LeakagePreventionSplitter
        
        embeddings, labels, groups = sample_data
        splitter = LeakagePreventionSplitter(random_state=42)
        
        folds = splitter.stratified_group_kfold(
            embeddings, labels, groups, n_splits=5
        )
        
        all_indices = set()
        for train_idx, val_idx in folds:
            # Validation set should be disjoint from training
            assert len(set(train_idx) & set(val_idx)) == 0
            
            # Collect all validation indices
            all_indices.update(val_idx)
        
        # Verify all samples are covered
        assert all_indices == set(range(len(labels)))


class TestMetricsComputation:
    """Tests for metric computation."""
    
    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions."""
        np.random.seed(42)
        
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 0, 0, 1, 1, 1, 0, 1])
        y_pred_proba = np.random.rand(10, 2)
        y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)
        
        return y_true, y_pred, y_pred_proba
    
    def test_metrics_computation(self, sample_predictions):
        """Test basic metric computation."""
        from src.metrics import MetricsComputer
        
        y_true, y_pred, y_pred_proba = sample_predictions
        computer = MetricsComputer()
        
        metrics = computer.compute_classification_metrics(
            y_true, y_pred, y_pred_proba
        )
        
        # Check all required metrics are present
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_weighted' in metrics
        
        # Check metric ranges
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
    
    def test_confusion_matrix(self, sample_predictions):
        """Test confusion matrix computation."""
        from src.metrics import MetricsComputer
        
        y_true, y_pred, _ = sample_predictions
        computer = MetricsComputer()
        
        cm = computer.compute_confusion_matrix(y_true, y_pred)
        
        # Check shape
        assert cm.shape == (2, 2)
        
        # Check that sum equals number of samples
        assert cm.sum() == len(y_true)
    
    def test_ece_computation(self, sample_predictions):
        """Test Expected Calibration Error computation."""
        from src.metrics import MetricsComputer
        
        y_true, _, y_pred_proba = sample_predictions
        computer = MetricsComputer()
        
        ece = computer.compute_ece(y_true, y_pred_proba)
        
        # ECE should be in [0, 1]
        assert 0 <= ece <= 1


class TestEnsembleMethods:
    """Tests for ensemble methods."""
    
    @pytest.fixture
    def sample_ensemble_predictions(self):
        """Create sample predictions from multiple models."""
        np.random.seed(42)
        
        n_samples = 50
        n_models = 3
        
        # Generate predictions from 3 models
        predictions_proba = [
            np.random.rand(n_samples, 2) for _ in range(n_models)
        ]
        
        # Normalize to valid probabilities
        predictions_proba = [
            p / p.sum(axis=1, keepdims=True) for p in predictions_proba
        ]
        
        # True labels
        y_true = np.random.randint(0, 2, n_samples)
        
        return predictions_proba, y_true
    
    def test_soft_voting(self, sample_ensemble_predictions):
        """Test soft voting ensemble."""
        from src.ensemble import EnsembleVoting
        
        predictions_proba, _ = sample_ensemble_predictions
        
        ensemble = EnsembleVoting(method='soft')
        ensemble_proba = ensemble.predict_proba(predictions_proba)
        
        # Check output shape
        assert ensemble_proba.shape == predictions_proba[0].shape
        
        # Check valid probabilities
        assert np.allclose(ensemble_proba.sum(axis=1), 1.0)
        assert np.all((ensemble_proba >= 0) & (ensemble_proba <= 1))
    
    def test_weighted_voting(self, sample_ensemble_predictions):
        """Test weighted voting ensemble."""
        from src.ensemble import EnsembleVoting
        
        predictions_proba, y_true = sample_ensemble_predictions
        
        ensemble = EnsembleVoting(method='weighted')
        ensemble.fit(predictions_proba, y_true)
        ensemble_proba = ensemble.predict_proba(predictions_proba)
        
        # Check output shape
        assert ensemble_proba.shape == predictions_proba[0].shape
        
        # Check weights are valid
        assert ensemble.weights is not None
        assert np.allclose(ensemble.weights.sum(), 1.0)
    
    def test_diversity_metrics(self, sample_ensemble_predictions):
        """Test ensemble diversity metrics."""
        from src.ensemble import DiversityMetrics
        
        predictions_proba, y_true = sample_ensemble_predictions
        
        # Convert to hard predictions
        predictions = [np.argmax(p, axis=1) for p in predictions_proba]
        
        disagreement = DiversityMetrics.compute_disagreement(predictions)
        
        # Disagreement should be in [0, 1]
        assert 0 <= disagreement <= 1


class TestCalibration:
    """Tests for calibration methods."""
    
    @pytest.fixture
    def sample_calibration_data(self):
        """Create sample data for calibration."""
        np.random.seed(42)
        
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
        y_pred_proba = np.random.rand(10, 2)
        y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)
        
        return y_true, y_pred_proba
    
    def test_temperature_scaling(self, sample_calibration_data):
        """Test temperature scaling calibration."""
        from src.calibration import TemperatureScaling
        
        y_true, y_pred_proba = sample_calibration_data
        
        calibrator = TemperatureScaling()
        calibrator.fit(y_pred_proba, y_true)
        calibrated = calibrator.predict_proba(y_pred_proba)
        
        # Check output shape
        assert calibrated.shape == y_pred_proba.shape
        
        # Check valid probabilities
        assert np.allclose(calibrated.sum(axis=1), 1.0)
    
    def test_isotonic_calibration(self, sample_calibration_data):
        """Test isotonic regression calibration."""
        from src.calibration import IsotonicCalibration
        
        y_true, y_pred_proba = sample_calibration_data
        
        calibrator = IsotonicCalibration()
        calibrator.fit(y_pred_proba, y_true)
        calibrated = calibrator.predict_proba(y_pred_proba)
        
        # Check output shape
        assert calibrated.shape == y_pred_proba.shape
        
        # Check valid probabilities
        assert np.allclose(calibrated.sum(axis=1), 1.0)
    
    def test_ece_computation(self, sample_calibration_data):
        """Test ECE computation."""
        from src.calibration import CalibrationAnalyzer
        
        y_true, y_pred_proba = sample_calibration_data
        
        ece = CalibrationAnalyzer.compute_expected_calibration_error(
            y_pred_proba, y_true
        )
        
        # ECE should be in [0, 1]
        assert 0 <= ece <= 1


class TestDataIntegrity:
    """Tests for data loading and integrity."""
    
    def test_embedding_loading(self):
        """Test loading embeddings from files."""
        from src.splits import EmbeddingDataLoader
        
        # Create temporary test data
        with tempfile.TemporaryDirectory() as tmpdir:
            embeddings = np.random.randn(100, 64)
            labels = np.random.randint(0, 2, 100)
            metadata = [
                {'file_name': f'file_{i}.wav', 'directory': f'dir_{i%5}',
                 'original_sample_idx': i, 'label': labels[i]}
                for i in range(100)
            ]
            
            # Save files
            emb_path = os.path.join(tmpdir, 'embeddings.npy')
            labels_path = os.path.join(tmpdir, 'labels.npy')
            metadata_path = os.path.join(tmpdir, 'metadata.pkl')
            
            np.save(emb_path, embeddings)
            np.save(labels_path, labels)
            
            import pickle
            with open(metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
            
            # Load and validate
            loader = EmbeddingDataLoader(emb_path, labels_path, metadata_path)
            
            assert loader.embeddings.shape == (100, 64)
            assert loader.labels.shape == (100,)
            assert len(loader.metadata) == 100


def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line(
        "markers", "leakage: test for data leakage prevention"
    )
    config.addinivalue_line(
        "markers", "calibration: test for calibration methods"
    )
    config.addinivalue_line(
        "markers", "ensemble: test for ensemble methods"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])