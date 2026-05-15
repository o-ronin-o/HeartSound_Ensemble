"""
Data loading and splitting with rigorous leakage prevention.

This module implements grouped splitting strategies to ensure that
windows from the same recording/patient never appear in both training
and validation folds.
"""
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, StratifiedKFold
import pickle


logger = logging.getLogger(__name__)


class EmbeddingDataLoader:
    """Load and manage PCG embeddings with metadata."""
    
    def __init__(self, embedding_path: str, label_path: str, metadata_path: str):
        """
        Initialize data loader.
        
        Args:
            embedding_path: Path to embeddings.npy
            label_path: Path to labels.npy
            metadata_path: Path to metadata.pkl
        """
        logger.info(f"Loading embeddings from {embedding_path}")
        self.embeddings = np.load(embedding_path, allow_pickle=False)
        
        logger.info(f"Loading labels from {label_path}")
        self.labels = np.load(label_path, allow_pickle=False)
        
        logger.info(f"Loading metadata from {metadata_path}")
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        self._validate_data()
        self._create_dataframe()
    
    def _validate_data(self):
        """Validate that data arrays are consistent."""
        n_embeddings = len(self.embeddings)
        n_labels = len(self.labels)
        n_metadata = len(self.metadata)
        
        assert n_embeddings == n_labels == n_metadata, \
            f"Data length mismatch: embeddings={n_embeddings}, labels={n_labels}, metadata={n_metadata}"
        
        logger.info(f"Data validation passed. Total samples: {n_embeddings}")
    
    def _create_dataframe(self):
        """Create pandas DataFrame from metadata for easier grouping."""
        self.df = pd.DataFrame(self.metadata)
        self.df['label'] = self.labels
        self.df['embedding_idx'] = np.arange(len(self.labels))
        
        # Extract file_id from 'file_name' or 'directory'
        if 'file_name' in self.df.columns:
            self.df['file_id'] = self.df['file_name'].apply(
                lambda x: x.split('.')[0] if x else None
            )
        else:
            self.df['file_id'] = self.df['directory'].apply(
                lambda x: x.replace('/', '_') if x else None
            )
        
        logger.info(f"Created metadata dataframe with columns: {self.df.columns.tolist()}")
        logger.info(f"Unique files: {self.df['file_id'].nunique()}")
        logger.info(f"Label distribution:\n{self.df['label'].value_counts()}")
    
    def get_label_distribution(self) -> Dict[int, int]:
        """Get distribution of labels."""
        return dict(self.df['label'].value_counts())
    
    def get_file_counts(self) -> Dict[str, int]:
        """Get number of samples per file."""
        return dict(self.df['file_id'].value_counts())
    
    def filter_labels(self, exclude_unknown: bool = False) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Filter data based on label strategy.
        
        Args:
            exclude_unknown: If True, remove samples with label -1 (unknown)
            
        Returns:
            Filtered embeddings, labels, and dataframe
        """
        if exclude_unknown:
            mask = self.df['label'] != -1
            logger.info(f"Filtering out {(~mask).sum()} unknown label samples")
        else:
            mask = np.ones(len(self.df), dtype=bool)
        
        filtered_df = self.df[mask].reset_index(drop=True)
        filtered_embeddings = self.embeddings[mask]
        filtered_labels = self.labels[mask]
        
        return filtered_embeddings, filtered_labels, filtered_df


class LeakagePreventionSplitter:
    """
    Implement grouped splitting strategies to prevent data leakage.
    
    Windows from the same recording/file MUST NEVER appear in both
    training and validation folds.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
    
    def stratified_group_kfold(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray,
        n_splits: int = 5,
        validate_leakage: bool = True
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Perform StratifiedGroupKFold splitting.
        
        Maintains class distribution while ensuring group separation.
        
        Args:
            embeddings: Feature array
            labels: Label array
            groups: Group/file IDs
            n_splits: Number of folds
            validate_leakage: Whether to validate no leakage occurs
            
        Returns:
            List of (train_idx, val_idx) tuples
        """
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state
        )
        
        folds = []
        for fold_idx, (train_idx, val_idx) in enumerate(
            sgkf.split(embeddings, labels, groups)
        ):
            if validate_leakage:
                self._validate_no_leakage(groups, train_idx, val_idx, fold_idx)
            folds.append((train_idx, val_idx))
        
        logger.info(f"Created {n_splits} folds using StratifiedGroupKFold")
        return folds
    
    def group_kfold(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray,
        n_splits: int = 5,
        validate_leakage: bool = True
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Perform GroupKFold splitting (no stratification).
        
        Ensures group separation without maintaining class distribution.
        Useful when class balance cannot be maintained.
        
        Args:
            embeddings: Feature array
            labels: Label array
            groups: Group/file IDs
            n_splits: Number of folds
            validate_leakage: Whether to validate no leakage occurs
            
        Returns:
            List of (train_idx, val_idx) tuples
        """
        gkf = GroupKFold(n_splits=n_splits)
        
        folds = []
        for fold_idx, (train_idx, val_idx) in enumerate(
            gkf.split(embeddings, labels, groups)
        ):
            if validate_leakage:
                self._validate_no_leakage(groups, train_idx, val_idx, fold_idx)
            folds.append((train_idx, val_idx))
        
        logger.info(f"Created {n_splits} folds using GroupKFold")
        return folds
    
    def stratified_kfold_with_group_validation(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray,
        n_splits: int = 5
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Stratified KFold with post-hoc leakage validation.
        
        Use only if group balance is very poor and StratifiedGroupKFold fails.
        Will warn if leakage is detected and suggest GroupKFold instead.
        
        Args:
            embeddings: Feature array
            labels: Label array
            groups: Group/file IDs
            n_splits: Number of folds
            
        Returns:
            List of (train_idx, val_idx) tuples
        """
        skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state
        )
        
        folds = []
        leakage_detected = False
        
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(embeddings, labels)):
            if self._check_leakage(groups, train_idx, val_idx):
                leakage_detected = True
                logger.warning(
                    f"Leakage detected in fold {fold_idx}. "
                    "Consider using GroupKFold or StratifiedGroupKFold instead."
                )
            folds.append((train_idx, val_idx))
        
        if not leakage_detected:
            logger.info(f"Created {n_splits} folds using StratifiedKFold (no leakage detected)")
        else:
            logger.warning(
                "Use GroupKFold or StratifiedGroupKFold to properly prevent leakage."
            )
        
        return folds
    
    def _validate_no_leakage(
        self,
        groups: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        fold_idx: int
    ) -> None:
        """
        Validate that no leakage occurs in this fold.
        Raises AssertionError if leakage is detected.
        """
        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])
        
        overlap = train_groups & val_groups
        
        assert len(overlap) == 0, \
            f"Leakage detected in fold {fold_idx}: {len(overlap)} groups appear in both train and val"
        
        logger.info(f"Fold {fold_idx}: Leakage validation passed. "
                   f"Train groups: {len(train_groups)}, Val groups: {len(val_groups)}")
    
    def _check_leakage(
        self,
        groups: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray
    ) -> bool:
        """Check if leakage exists (returns boolean instead of raising)."""
        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])
        overlap = train_groups & val_groups
        return len(overlap) > 0


def create_grouped_split(
    data_loader: EmbeddingDataLoader,
    n_splits: int = 5,
    strategy: str = "stratified_group",
    exclude_unknown: bool = False,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    """
    Convenience function to create grouped splits.
    
    Args:
        data_loader: EmbeddingDataLoader instance
        n_splits: Number of folds
        strategy: "stratified_group", "group", or "stratified"
        exclude_unknown: Whether to exclude unknown labels
        random_state: Random seed
        
    Returns:
        embeddings, labels, folds, dataframe
    """
    embeddings, labels, df = data_loader.filter_labels(exclude_unknown=exclude_unknown)
    
    # Get group IDs from file_id
    groups = df['file_id'].values
    
    splitter = LeakagePreventionSplitter(random_state=random_state)
    
    if strategy == "stratified_group":
        folds = splitter.stratified_group_kfold(embeddings, labels, groups, n_splits)
    elif strategy == "group":
        folds = splitter.group_kfold(embeddings, labels, groups, n_splits)
    elif strategy == "stratified":
        folds = splitter.stratified_kfold_with_group_validation(embeddings, labels, groups, n_splits)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    return embeddings, labels, folds, df