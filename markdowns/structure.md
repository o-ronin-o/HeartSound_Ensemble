# Project Structure Guide

This document explains the organization and purpose of each component in the PCG Ensemble Learning Framework.

## Directory Structure

```
pcg-ensemble/
│
├── README.md                           # Main documentation
├── requirements.txt                    # Python dependencies
├── run_experiments.py                  # Main experiment runner
│
├── src/                                # Core framework code
│   ├── __init__.py                    # Package initialization
│   ├── utils.py                       # Utility functions
│   ├── splits.py                      # Data splitting with leakage prevention
│   ├── baseline.py                    # Baseline models
│   ├── ensemble.py                    # Ensemble methods
│   ├── calibration.py                 # Calibration methods
│   ├── metrics.py                     # Evaluation metrics
│   ├── train.py                       # Main training pipeline
│   └── visualization.py               # Visualization tools
│
├── configs/                            # Configuration files
│   └── default_config.yaml            # Default experiment configuration
│
├── embeddings/                         # Precomputed embeddings (user-provided)
│   ├── pcg_embeddings.npy             # Embedding matrix
│   ├── pcg_labels.npy                 # Label array
│   └── embedding_metadata.pkl         # Metadata dictionary
│
├── tests/                              # Test suite
│   └── test_framework.py              # Comprehensive tests
│
├── notebooks/                          # Example notebooks
│   └── example_usage.py               # Quick start guide
│
├── reports/                            # Report templates
│   ├── technical_report_template.md   # Technical report template
│   └── model_card_template.md         # Model card template
│
├── experiments/                        # Experiment outputs (auto-generated)
│   └── exp_YYYYMMDD_HHMMSS/
│       ├── experiment_config.yaml     # Saved configuration
│       ├── results.json               # Numerical results
│       ├── logs/
│       │   └── experiment.log         # Detailed log
│       └── figures/                   # Generated visualizations
│
└── data/                               # Optional: raw data (not used)
    └── (PCG audio files for future embedding generation)
```

## Core Module Descriptions

### 1. `src/utils.py` - Utilities
**Purpose**: General utilities for reproducibility and logging

**Key Functions**:
- `set_seed()`: Set random seeds for reproducibility
- `setup_logging()`: Configure logging to file and console
- `save_json()`, `load_json()`: JSON serialization
- `create_experiment_dir()`: Create timestamped experiment directories
- `get_system_info()`: Capture system information for documentation

**Usage**: Used by all other modules for consistent logging and seed management

---

### 2. `src/splits.py` - Data Splitting
**Purpose**: Load embeddings and prevent data leakage through grouped splitting

**Key Classes**:
- `EmbeddingDataLoader`: Load embeddings, labels, and metadata
- `LeakagePreventionSplitter`: Implements StratifiedGroupKFold, GroupKFold, etc.

**Key Functions**:
- `create_grouped_split()`: Convenience function for creating grouped splits

**Critical**: Ensures windows from the same patient/file never leak between folds

**Usage**:
```python
data_loader = EmbeddingDataLoader(emb_path, labels_path, metadata_path)
embeddings, labels, folds, df = create_grouped_split(
    data_loader,
    n_splits=5,
    strategy="stratified_group"
)
```

---

### 3. `src/baseline.py` - Baseline Models
**Purpose**: Implement and manage baseline models

**Key Classes**:
- `BaselineModels`: Factory for creating baseline models
- `PreprocessingPipeline`: Standardization wrapper
- `ModelTrainer`: Training interface with preprocessing

**Models Included**:
- Logistic Regression (linear baseline)
- Linear SVM (margin-based)
- K-Nearest Neighbors (geometric)
- XGBoost (gradient boosting)
- Multi-layer Perceptron (neural network)

**Usage**:
```python
baselines = BaselineModels.create_all_baselines()
trainer = ModelTrainer()
trainer.train_model(X_train, y_train, "model_name", model)
y_pred = trainer.predict(X_test, "model_name")
y_pred_proba = trainer.predict_proba(X_test, "model_name")
```

---

### 4. `src/ensemble.py` - Ensemble Methods
**Purpose**: Implement ensemble learning and diversity metrics

**Key Classes**:
- `EnsembleVoting`: Soft/weighted voting
- `StackingEnsemble`: Stacking with meta-learner (OOF-based)
- `DiversityMetrics`: Measure ensemble diversity

**Diversity Metrics**:
- Q-Statistic (pairwise agreement)
- Disagreement Score (proportion disagreeing)
- Prediction Correlation (confidence similarity)

**Usage**:
```python
ensemble = EnsembleVoting(method='soft')
ensemble_proba = ensemble.predict_proba([pred1, pred2, pred3])

diversity = DiversityMetrics.compute_disagreement([pred1, pred2, pred3])
```

---

### 5. `src/calibration.py` - Calibration Methods
**Purpose**: Improve and measure calibration of confidence scores

**Key Classes**:
- `TemperatureScaling`: Learn single temperature parameter
- `IsotonicCalibration`: Non-parametric monotonic calibration
- `CalibrationAnalyzer`: Compute calibration metrics

**Metrics**:
- Expected Calibration Error (ECE)
- Maximum Calibration Error (MCE)
- Brier Score
- Calibration curves

**Usage**:
```python
calibrator = TemperatureScaling()
calibrator.fit(y_pred_cal, y_cal)
y_pred_calibrated = calibrator.predict_proba(y_pred_test)

ece = CalibrationAnalyzer.compute_expected_calibration_error(
    y_pred_calibrated, y_test
)
```

---

### 6. `src/metrics.py` - Evaluation Metrics
**Purpose**: Comprehensive metric computation with statistical rigor

**Key Classes**:
- `MetricsComputer`: Individual metric computation
- `CrossValidationMetrics`: Aggregate across folds
- `BootstrapMetrics`: Bootstrap confidence intervals

**Metrics Computed**:
- Classification: Accuracy, Precision, Recall, F1 (macro/weighted)
- Ranking: AUROC, AUPRC
- Binary: Sensitivity, Specificity
- Calibration: ECE, Brier Score

**Usage**:
```python
computer = MetricsComputer()
metrics = computer.compute_classification_metrics(y_true, y_pred, y_pred_proba)

agg = CrossValidationMetrics.aggregate_fold_metrics(fold_metrics_list)
print(CrossValidationMetrics.print_cv_results(agg))
```

---

### 7. `src/train.py` - Training Pipeline
**Purpose**: Orchestrate the complete experiment pipeline

**Key Class**:
- `PCGEnsembleFramework`: Main framework class

**Key Methods**:
- `run_baseline_comparison()`: Train and evaluate all baselines
- `run_ensemble_evaluation()`: Compare ensemble methods
- `run_calibration_analysis()`: Analyze and improve calibration
- `run_full_experiment()`: Run complete pipeline

**Usage**:
```python
framework = PCGEnsembleFramework(
    embeddings_path="...",
    labels_path="...",
    metadata_path="..."
)

results = framework.run_full_experiment(
    exclude_unknown=False,
    strategy="stratified_group",
    ensemble_method="soft_voting"
)
```

---

### 8. `src/visualization.py` - Visualization Tools
**Purpose**: Generate publication-quality visualizations

**Key Class**:
- `EnsembleVisualizer`: Create various plots

**Plots**:
- ROC curves and PR curves
- Confusion matrices
- Calibration curves (reliability diagrams)
- Metric comparison
- Embedding visualization (PCA/UMAP)
- Confidence distributions

**Usage**:
```python
visualizer = EnsembleVisualizer(output_dir="figures")
visualizer.plot_roc_curves(y_true, predictions_proba_dict)
visualizer.plot_calibration_curve(mean_conf, mean_acc)
visualizer.plot_embedding_visualization(embeddings, labels, method='pca')
```

---

## Configuration System

### `configs/default_config.yaml`

The main configuration file controls all experiment parameters:

```yaml
data:
  embeddings_path: "..."
  exclude_unknown: false
  split_strategy: "stratified_group"
  n_splits: 5

models:
  baselines: [logistic_regression, linear_svm, knn, xgboost, mlp]

ensemble:
  methods: [soft_voting, weighted_voting, stacking]

calibration:
  methods: [temperature_scaling, isotonic_regression]

evaluation:
  metrics: [accuracy, precision, recall, f1_weighted, auroc, auprc]
```

All experiment decisions are configurable via YAML.

---

## Experiment Workflow

### Running a Standard Experiment

```bash
# 1. Place embeddings in embeddings/
# 2. Run experiment
python run_experiments.py --config configs/default_config.yaml

# 3. Results appear in experiments/exp_YYYYMMDD_HHMMSS/
```

### Output Structure

```
experiments/exp_YYYYMMDD_HHMMSS/
├── experiment_config.yaml          # Configuration used
├── logs/
│   └── experiment.log              # Detailed log
├── results.json                    # All numerical results
└── figures/
    ├── roc_curves.png
    ├── pr_curves.png
    ├── confusion_matrices_*.png
    ├── calibration_*.png
    ├── metric_comparison.png
    ├── embeddings_pca.png
    └── confidence_distribution.png
```

---

## Testing

### Run Tests

```bash
pytest tests/test_framework.py -v

# Test specific component
pytest tests/test_framework.py::TestLeakagePreventionSplitter -v
```

### Critical Tests

1. **Leakage Prevention**: Verify no groups leak between folds
2. **Metrics Computation**: Verify metric ranges and shapes
3. **Calibration**: Check calibrated probabilities sum to 1.0
4. **Data Integrity**: Validate loaded data shapes and values

---

## Key Design Patterns

### 1. Modularity
Each component is independent and can be used separately:
```python
# Use just the splitter
splitter = LeakagePreventionSplitter()
folds = splitter.stratified_group_kfold(embeddings, labels, groups)

# Use just the calibrator
calibrator = TemperatureScaling()
calibrator.fit(y_pred_proba, y_true)
```

### 2. Configuration Over Code
All decisions via YAML config, not hardcoded:
```python
# Load config
config = load_config("configs/my_config.yaml")

# Use values from config
framework = PCGEnsembleFramework(
    n_splits=config['data']['n_splits'],
    strategy=config['data']['split_strategy']
)
```

### 3. Logging Everywhere
All important steps logged:
```python
logger.info("Training model...")
# Appears in logs/experiment.log and console
```

### 4. Reproducibility First
Random seeds fixed, configs saved, output directories timestamped:
```python
set_seed(42)  # Deterministic
save_experiment_config(config, output_dir)  # For reproducibility
```

---

## Extending the Framework

### Add a New Baseline Model

1. Add method to `BaselineModels` in `src/baseline.py`
2. Include in `create_all_baselines()`
3. Update config

### Add a New Metric

1. Add computation method to `MetricsComputer` in `src/metrics.py`
2. Call in evaluation loop
3. Update report templates

### Add a New Ensemble Method

1. Create class in `src/ensemble.py`
2. Implement `fit()` and `predict()` methods
3. Update `run_ensemble_evaluation()` in `src/train.py`

### Add a New Visualization

1. Add method to `EnsembleVisualizer` in `src/visualization.py`
2. Call in experiment pipeline
3. Update report

---

## Troubleshooting Guide

### Problem: "Leakage detected in fold"
**Solution**: Use `strategy: "stratified_group"` instead of `"stratified"`

### Problem: UMAP not installed
**Solution**: Framework falls back to PCA automatically, or install with:
```bash
pip install umap-learn
```

### Problem: Models failing with NaN/inf
**Solution**: Check embeddings are valid:
```python
assert not np.any(np.isnan(embeddings))
assert not np.any(np.isinf(embeddings))
```

### Problem: Very slow training
**Solution**: 
- Reduce dataset size
- Reduce `n_splits`
- Disable XGBoost (slow on CPU)

---

## Performance Optimization

### For Large Datasets

1. **Reduce Folds**: Use `n_splits=3` instead of 5
2. **Skip Expensive Models**: Remove MLP, use simpler models
3. **Parallel Training**: Set `n_jobs=-1` in model configs
4. **Limit Bootstrap**: Reduce `n_bootstrap` in metrics config

### For Limited Memory

1. **Batch Processing**: Process folds sequentially (current design)
2. **Reduce Embedding Dimension**: PCA before ensemble
3. **Skip Visualization**: Disable in config if memory-critical

---

## Citation & References

If using this framework:

```bibtex
@software{pcg_ensemble_2024,
  title={PCG Ensemble Learning Framework},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/pcg-ensemble}
}
```

Key Papers:
- TS2Vec: Yue et al., "Towards Universal Representation for Time Series"
- Calibration: Guo et al., "On Calibration of Modern Neural Networks"
- GroupKFold: Standard practice in medical ML to prevent leakage

---

## Support & Contributing

For issues, improvements, or questions:
- Review README.md for user guide
- Check test_framework.py for usage examples
- Read inline code comments for implementation details
- Open GitHub issues with reproducible examples

Happy experimenting!