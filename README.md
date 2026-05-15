# PCG Ensemble Learning Framework

A research-oriented, scientifically rigorous framework for ensemble learning on phonocardiogram (PCG) audio embeddings using precomputed TS2Vec representations.

## Philosophy

This framework prioritizes:

- **Empirical Validity**: All conclusions emerge from experiments, metrics, and statistical analysis
- **Reproducibility**: Full configuration management, logging, and seed control
- **Leakage Prevention**: Critical for biomedical AI; grouped splitting ensures no patient/file leakage
- **Flexibility**: Configurable strategies for data handling, model selection, and ensemble construction
- **Evidence-Driven Design**: No predetermined conclusions; hypothesis-driven experimentation

## Features

### Core Components

#### 1. Data Management with Leakage Prevention
- **EmbeddingDataLoader**: Load and validate precomputed TS2Vec embeddings
- **LeakagePreventionSplitter**: 
  - StratifiedGroupKFold (maintains class balance while preventing leakage)
  - GroupKFold (pure group separation)
  - StratifiedKFold with validation
- **Validation**: Automatic checks that no files/patients leak across folds

#### 2. Baseline Models
All required baselines implemented:
- **Logistic Regression**: Linear separability baseline
- **Linear SVM**: Margin-based classifier
- **K-Nearest Neighbors**: Geometric structure baseline
- **XGBoost**: Gradient boosting comparison
- **Multi-layer Perceptron**: Small neural network on embeddings

#### 3. Ensemble Methods
- **Soft Voting**: Average probability predictions
- **Weighted Voting**: Learn optimal model weights
- **Stacking**: Meta-learner with out-of-fold (OOF) predictions for leakage prevention

#### 4. Diversity Metrics
- **Q-Statistic**: Pairwise model agreement/disagreement
- **Disagreement Score**: Proportion of samples where models disagree
- **Prediction Correlation**: Similarity of model confidence distributions

#### 5. Calibration & Uncertainty
- **Temperature Scaling**: Learns single temperature parameter
- **Isotonic Regression**: Non-parametric calibration mapping
- **Calibration Analysis**:
  - Expected Calibration Error (ECE)
  - Maximum Calibration Error (MCE)
  - Brier Score
  - Calibration curves

#### 6. Comprehensive Evaluation
**Metrics Computed**:
- Accuracy, Precision, Recall
- Macro F1, Weighted F1
- AUROC, AUPRC
- Sensitivity, Specificity
- Confusion matrices

**Statistical Rigor**:
- Cross-validation across folds
- Mean ± std for all metrics
- Bootstrap confidence intervals
- Variance reporting

#### 7. Visualization & Analysis
- ROC curves and PR curves
- Confusion matrices
- Calibration curves (reliability diagrams)
- Metric comparison plots
- Embedding visualization (PCA/UMAP)
- Confidence distributions
- Error analysis

## Installation

```bash
# Clone or navigate to project directory
cd pcg-ensemble

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- numpy, scipy
- scikit-learn
- xgboost
- pandas, matplotlib, seaborn
- umap-learn (optional, for embedding visualization)
- pyyaml
- tqdm

## Quick Start

### 1. Prepare Your Embeddings

Place your precomputed embeddings in the `embeddings/` directory:

```
embeddings/
├── pcg_embeddings.npy      # Shape: (n_samples, embedding_dim)
├── pcg_labels.npy          # Shape: (n_samples,), values: {0=Normal, 1=Abnormal, -1=Unknown}
└── embedding_metadata.pkl  # List/dict with: file_name, directory, original_sample_idx, label
```

### 2. Run Default Experiment

```bash
python run_experiments.py
```

This will:
- Load your embeddings
- Run baseline model comparison
- Evaluate ensemble methods
- Perform calibration analysis
- Generate visualizations
- Create technical report
- Save results to `experiments/exp_YYYYMMDD_HHMMSS/`

### 3. Custom Configuration

Edit `configs/default_config.yaml` or create a new config:

```bash
python run_experiments.py --config configs/custom_config.yaml --output-dir experiments/my_run
```

## Configuration

### Key Configuration Parameters

```yaml
data:
  embeddings_path: "embeddings/pcg_embeddings.npy"
  labels_path: "embeddings/pcg_labels.npy"
  metadata_path: "embeddings/embedding_metadata.pkl"
  exclude_unknown: false          # Remove label -1 samples
  split_strategy: "stratified_group"  # Prevent leakage
  n_splits: 5                     # Cross-validation folds
  random_state: 42

models:
  baselines: [logistic_regression, linear_svm, knn, xgboost, mlp]
  
ensemble:
  methods: [soft_voting, weighted_voting]
  
calibration:
  methods: [temperature_scaling, isotonic_regression]
  n_bins: 10
```

See `configs/default_config.yaml` for all available options.

## Usage Examples

### 1. Standard Baseline Comparison

```python
from src.train import PCGEnsembleFramework

framework = PCGEnsembleFramework(
    embeddings_path="embeddings/pcg_embeddings.npy",
    labels_path="embeddings/pcg_labels.npy",
    metadata_path="embeddings/embedding_metadata.pkl",
    n_splits=5
)

baseline_results = framework.run_baseline_comparison(
    exclude_unknown=False,
    strategy="stratified_group",
    class_weight="balanced"
)
```

### 2. Ensemble Evaluation

```python
ensemble_results = framework.run_ensemble_evaluation(
    ensemble_method="soft_voting",
    exclude_unknown=False,
    strategy="stratified_group"
)
```

### 3. Calibration Analysis

```python
calibration_results = framework.run_calibration_analysis(
    exclude_unknown=False,
    strategy="stratified_group"
)
```

### 4. Full Experiment Pipeline

```python
all_results = framework.run_full_experiment(
    exclude_unknown=False,
    strategy="stratified_group",
    ensemble_method="soft_voting",
    class_weight="balanced"
)
```

## Data Leakage Prevention

### Why It Matters
Medical AI requires rigorous leakage prevention. Windows from the same recording/patient must never appear in both training and validation sets.

### Implementation
The framework uses **GroupKFold** variants:

```python
from src.splits import LeakagePreventionSplitter

splitter = LeakagePreventionSplitter()

# StratifiedGroupKFold: Maintains class distribution + prevents leakage
folds = splitter.stratified_group_kfold(
    embeddings, labels, groups, 
    n_splits=5, 
    validate_leakage=True
)

# Automatic validation ensures no groups leak between folds
```

### Verification
The framework automatically validates:
- ✓ No shared file IDs between folds
- ✓ No metadata overlap
- ✓ Proper group separation

## Unknown Label Handling

The framework supports configurable strategies for handling uncertain labels (-1):

### Strategy 1: Exclude Unknown
```python
framework.run_baseline_comparison(exclude_unknown=True)
```
Removes uncertain samples entirely.

### Strategy 2: Include as Data
```python
framework.run_baseline_comparison(exclude_unknown=False)
```
Trains on all data, but evaluates only on known labels.

### Strategy 3: Use for Uncertainty Estimation
Unknown labels can be used to study model confidence on uncertain data.

## Output Structure

```
experiments/exp_YYYYMMDD_HHMMSS/
├── experiment_config.yaml          # Saved configuration
├── logs/
│   └── experiment.log              # Detailed experiment log
├── results.json                    # Numerical results
├── figures/
│   ├── roc_curves.png
│   ├── pr_curves.png
│   ├── confusion_matrix_*.png
│   ├── calibration_*.png
│   ├── metric_comparison.png
│   ├── embeddings_pca.png
│   └── confidence_distribution.png
└── reports/
    ├── technical_report.md         # Detailed analysis report
    └── model_card.md               # Model summary and limitations
```

## Understanding Results

### Baseline Results
Shows performance of individual models. Look for:
- Which baseline performs best?
- Do simpler models (LogReg) perform similarly to complex ones (MLP)?
- Is there high variance across folds?

### Ensemble Results
Compare ensemble to best baseline:
- Does ensemble improve over best single model?
- By how much? Is it statistically significant?
- What is the disagreement between models?

### Calibration Results
Examines reliability of confidence:
- What is the ECE before/after calibration?
- Are models overconfident?
- Which calibration method works better?

## Key Design Decisions

### 1. No Predetermined Architecture
The framework does NOT assume:
- Ensembles always beat single models
- Stacking is superior
- KNN is meaningful
- MLP is optimal
- Unknown labels should be discarded

All conclusions emerge from experiments.

### 2. Leakage Prevention First
Unlike many ML projects, biomedical AI **requires** grouped splitting. This is not optional.

### 3. Configurability Over Hardcoding
Every major decision is configurable via YAML:
- Unknown label handling
- Split strategy
- Model selection
- Ensemble method
- Calibration approach

### 4. Statistical Rigor
All results include:
- Mean ± std across folds
- Confidence intervals via bootstrap
- Per-fold metrics for analysis
- Statistical tests (optional)

### 5. Research-Friendly Not Enterprise
The code prioritizes:
- Clarity and readability
- Extensibility for new experiments
- Lightweight structure
- Easy to debug

Over:
- Production robustness
- Microservice architecture
- Complex deployment

## Extending the Framework

### Add a New Baseline Model
```python
# In src/baseline.py
@staticmethod
def create_my_model():
    return MyModelClass(hyperparams)

# In BaselineModels.create_all_baselines()
models['my_model'] = BaselineModels.create_my_model()
```

### Add a New Ensemble Method
```python
# In src/ensemble.py
class MyEnsemble:
    def fit(self, predictions, labels):
        # Your ensemble logic
        pass
    
    def predict(self, predictions):
        # Return predictions
        pass
```

### Add a New Evaluation Metric
```python
# In src/metrics.py
@staticmethod
def compute_my_metric(y_true, y_pred):
    # Your metric computation
    return metric_value
```

### Add Visualization
```python
# In src/visualization.py
def plot_my_analysis(self, data, save_path=None):
    plt.figure(figsize=self.figsize)
    # Your plotting code
    plt.savefig(save_path or f"{self.output_dir}/my_plot.png")
```

## Troubleshooting

### Issue: "Leakage detected in fold"
**Solution**: Use `strategy: "stratified_group"` instead of `strategy: "stratified"` in config.

### Issue: "Not enough samples in fold"
**Solution**: 
- Increase `n_splits` (use 3 instead of 5)
- Or check if `exclude_unknown: true` removes too many samples

### Issue: Models fail with "Input has NaN/inf"
**Solution**: Embeddings may have invalid values. Check:
```python
import numpy as np
embeddings = np.load("embeddings/pcg_embeddings.npy")
assert not np.any(np.isnan(embeddings))
assert not np.any(np.isinf(embeddings))
```

### Issue: XGBoost training is very slow
**Solution**: Reduce `n_estimators` in config or reduce dataset size with `n_splits=3`.

## Important Limitations

1. **No Real Embedding Regeneration**: Currently assumes TS2Vec embeddings exist. Support for regeneration is future work.

2. **Binary Classification**: Current metrics assume binary classification (Normal/Abnormal). Multi-class support needs extension.

3. **Window-Level Only**: Current evaluation is per-window. Per-patient aggregation is optional future work.

4. **No Temporal Modeling**: Framework ignores temporal relationships between windows from same recording. This is intentional (to avoid leakage) but limits modeling capability.

5. **Small Dataset Limitations**: With limited unique patients/files, even grouped splitting may have correlation issues.

## Papers & References

Key concepts implemented:

- **Grouped K-Fold**: Prevents leakage in time series / temporal data
- **Temperature Scaling**: Guo et al., "On Calibration of Modern Neural Networks"
- **Isotonic Regression**: Calibration via non-parametric regression
- **Q-Statistic**: Diversity metric for ensemble learning
- **ECE**: Calibration metric for classification

## Citation

If you use this framework in research, please cite:

```bibtex
@software{pcg_ensemble_2024,
  title={PCG Ensemble Learning Framework},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/pcg-ensemble}
}
```

## License

MIT License - See LICENSE file for details

## Contributing

Contributions welcome! Please:

1. Maintain empirical rigor
2. Add tests for new features
3. Document configuration changes
4. Update README for user-facing changes

## Contact & Support

For issues, questions, or suggestions:
- Open an issue in the repository
- Check existing documentation
- Review example configurations

---

**Happy experimenting!** Remember: the goal is to discover what works for YOUR data through rigorous, hypothesis-driven experimentation.