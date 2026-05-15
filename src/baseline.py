"""
Baseline models for ensemble comparison.

Implements:
- Logistic Regression
- Linear SVM
- K-Nearest Neighbors
- Gradient Boosting (XGBoost)
- Multi-layer Perceptron (MLP)
"""
import numpy as np
import logging
from typing import Tuple, Dict, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


logger = logging.getLogger(__name__)


class BaselineModels:
    """Factory for creating baseline models."""
    
    @staticmethod
    def create_logistic_regression(
        class_weight: Optional[str] = 'balanced',
        max_iter: int = 1000,
        random_state: int = 42
    ):
        """
        Create Logistic Regression baseline.
        
        Good for understanding linear separability.
        """
        return LogisticRegression(
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=random_state,
            solver='lbfgs'
        )
    
    @staticmethod
    def create_linear_svm(
        class_weight: Optional[str] = 'balanced',
        max_iter: int = 2000,
        random_state: int = 42
    ):
        """
        Create Linear SVM baseline.
        
        Useful for margin-based classification.
        """
        return LinearSVC(
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=random_state,
            loss='squared_hinge',
            dual=False
        )
    
    @staticmethod
    def create_knn(
        n_neighbors: int = 5,
        metric: str = 'euclidean'
    ):
        """
        Create K-Nearest Neighbors baseline.
        
        Note: KNN doesn't learn a parametric model.
        Consider if embeddings have geometric structure.
        """
        return KNeighborsClassifier(
            n_neighbors=n_neighbors,
            metric=metric,
            n_jobs=-1
        )
    
    @staticmethod
    def create_xgboost(
        n_estimators: int = 100,
        max_depth: int = 5,
        learning_rate: float = 0.1,
        scale_pos_weight: Optional[float] = None,
        random_state: int = 42
    ):
        """
        Create XGBoost baseline.
        
        Powerful gradient boosting method.
        """
        return xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )
    
    @staticmethod
    def create_mlp(
        hidden_layer_sizes: Tuple[int, ...] = (128, 64, 32),
        activation: str = 'relu',
        learning_rate_init: float = 0.001,
        max_iter: int = 200,
        batch_size: int = 32,
        early_stopping: bool = True,
        random_state: int = 42
    ):
        """
        Create Multi-layer Perceptron baseline.
        
        Small neural network on top of embeddings.
        """
        return MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            batch_size=batch_size,
            early_stopping=early_stopping,
            validation_fraction=0.1,
            random_state=random_state,
            n_iter_no_change=10,
            verbose=False
        )
    
    @staticmethod
    def create_all_baselines(
        class_weight: str = 'balanced',
        random_state: int = 42
    ) -> Dict[str, object]:
        """
        Create all baseline models.
        
        Returns:
            Dictionary mapping model name to model instance
        """
        models = {
            'logistic_regression': BaselineModels.create_logistic_regression(
                class_weight=class_weight,
                random_state=random_state
            ),
            'linear_svm': BaselineModels.create_linear_svm(
                class_weight=class_weight,
                random_state=random_state
            ),
            'knn': BaselineModels.create_knn(n_neighbors=5),
            'xgboost': BaselineModels.create_xgboost(
                scale_pos_weight=1.0 if class_weight else None,
                random_state=random_state
            ),
            'mlp': BaselineModels.create_mlp(random_state=random_state),
        }
        
        logger.info(f"Created {len(models)} baseline models")
        return models


class PreprocessingPipeline:
    """Preprocessing for models that need scaling."""
    
    def __init__(self, standardize: bool = True):
        self.standardize = standardize
        self.scaler = StandardScaler() if standardize else None
    
    def fit(self, X: np.ndarray) -> None:
        """Fit preprocessing pipeline."""
        if self.scaler is not None:
            self.scaler.fit(X)
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply preprocessing."""
        if self.scaler is not None:
            return self.scaler.transform(X)
        return X
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform."""
        self.fit(X)
        return self.transform(X)


class ModelTrainer:
    """Train models with proper preprocessing."""
    
    def __init__(self, use_scaling: bool = True, random_state: int = 42):
        self.use_scaling = use_scaling
        self.random_state = random_state
        self.models = {}
        self.preprocessors = {}
    
    def train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_name: str,
        model,
        use_scaler: Optional[bool] = None
    ) -> Tuple[object, object]:
        """
        Train a single model with preprocessing.
        
        Args:
            X_train: Training features
            y_train: Training labels
            model_name: Name for tracking
            model: Model instance
            use_scaler: Override default scaling behavior
            
        Returns:
            Trained model, scaler (if used)
        """
        use_scale = use_scaler if use_scaler is not None else self.use_scaling
        
        X_processed = X_train.copy()
        scaler = None
        
        if use_scale:
            scaler = StandardScaler()
            X_processed = scaler.fit_transform(X_train)
        
        logger.info(f"Training {model_name}...")
        model.fit(X_processed, y_train)
        
        self.models[model_name] = model
        self.preprocessors[model_name] = scaler
        
        logger.info(f"{model_name} trained successfully")
        
        return model, scaler
    
    def predict(
        self,
        X_test: np.ndarray,
        model_name: str
    ) -> np.ndarray:
        """
        Make predictions with proper preprocessing.
        
        Args:
            X_test: Test features
            model_name: Model name
            
        Returns:
            Predictions
        """
        X_processed = X_test.copy()
        
        scaler = self.preprocessors.get(model_name)
        if scaler is not None:
            X_processed = scaler.transform(X_test)
        
        return self.models[model_name].predict(X_processed)
    
    def predict_proba(
        self,
        X_test: np.ndarray,
        model_name: str
    ) -> np.ndarray:
        """
        Make probability predictions with proper preprocessing.
        
        Args:
            X_test: Test features
            model_name: Model name
            
        Returns:
            Probability predictions
        """
        X_processed = X_test.copy()
        
        scaler = self.preprocessors.get(model_name)
        if scaler is not None:
            X_processed = scaler.transform(X_test)
        
        model = self.models[model_name]
        
        # Handle models without predict_proba
        if not hasattr(model, 'predict_proba'):
            # Use decision function if available
            if hasattr(model, 'decision_function'):
                decision = model.decision_function(X_processed)
                # Convert to probabilities using sigmoid
                proba = 1 / (1 + np.exp(-decision))
                if proba.ndim == 1:
                    proba = np.column_stack([1 - proba, proba])
                return proba
            else:
                # Fallback: one-hot encode predictions
                preds = model.predict(X_processed)
                return np.column_stack([
                    preds == 0,
                    preds == 1
                ]).astype(float)
        
        return model.predict_proba(X_processed)