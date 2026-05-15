# Implementation Guide & Best Practices

Complete guide for using and extending the PCG Ensemble Learning Framework for rigorous biomedical AI research.

## Table of Contents

1. [Quick Start (5 minutes)](#quick-start)
2. [Data Preparation](#data-preparation)
3. [Baseline Models & Feature Analysis](#baselines)
4. [Ensemble Methods](#ensemble)
5. [Calibration for Medical AI](#calibration)
6. [Statistical Rigor](#statistics)
7. [Error Analysis](#errors)
8. [Ethical AI Considerations](#ethics)
9. [Common Pitfalls](#pitfalls)
10. [Advanced Customization](#advanced)

---

## Quick Start (5 minutes)

### 1. Install Dependencies
```bash
cd pcg-ensemble
pip install -r requirements.txt
```

### 2. Prepare Embeddings
Place your precomputed embeddings in `embeddings/`:
```
embeddings/
├── pcg_embeddings.npy      # Shape: (n_samples, embedding_dim)
├── pcg_labels.npy          # Shape: (n_samples,) with values {0, 1, -1}
└── embedding_metadata.pkl  # List of dicts with file_name, label, etc.
```

### 3. Run Experiment
```bash
python run_experiments.py --config configs/default_config.yaml
```

### 4. Check Results
```
experiments/exp_YYYYMMDD_HHMMSS/
├── results.json           # Numerical results
├── logs/experiment.log    # Detailed execution log
└── figures/               # ROC curves, calibration plots, etc.
```

---

## Data Preparation

### 1. Metadata Requirements

The metadata pickle file must contain a list or dict with these fields per sample:

```python
metadata = [
    {
        'file_name': 'patient_001_recording_1.wav',    # Unique file identifier
        'directory': 'data/subject_001/',               # Recording location
        'original_sample_idx': 0,                        # Index in original file
        'label': 0,                                      # 0=Normal, 1=Abnormal, -1=Unknown
    },
    # ... more samples
]
```

**Important**: 
- `file_name` or `directory` is used to identify groups (same patient)
- `label` controls which samples are used for training/evaluation

### 2. Embedding Validation

Before running experiments, validate embeddings:

```python
import numpy as np

embeddings = np.load("embeddings/pcg_embeddings.npy")
labels = np.load("embeddings/pcg_labels.npy")

# Check shapes
print(f"Embeddings shape: {embeddings.shape}")  # (n_samples, n_features)
print(f"Labels shape: {labels.shape}")          # (n_samples,)

# Check for invalid values
assert not np.any(np.isnan(embeddings)), "NaN in embeddings"
assert not np.any(np.isinf(embeddings)), "Inf in embeddings"
assert not np.any(np.isnan(labels)), "NaN in labels"

# Check label values
print(f"Unique labels: {np.unique(labels)}")  # Should include 0, 1, and optionally -1

# Check class balance
unique, counts = np.unique(labels[labels != -1], return_counts=True)
print(f"Label distribution: {dict(zip(unique, counts))}")
```

### 3. Missing Metadata

If metadata is incomplete, create it from file information:

```python
import os
from pathlib import Path

metadata = []
for idx, filepath in enumerate(sorted(glob.glob("data/**/*.wav"))):
    metadata.append({
        'file_name': Path(filepath).name,
        'directory': str(Path(filepath).parent),
        'original_sample_idx': idx,
        'label': 0,  # Add ground truth here
    })
```

---

## Baseline Models & Feature Analysis

### Why Baselines Matter

Baselines answer critical questions:
1. **Are embeddings useful?** (Logistic Regression baseline)
2. **Is there geometric structure?** (KNN baseline)
3. **Can we overfit?** (Complex models like MLP)
4. **What's the performance ceiling?** (Best single model)

### Interpreting Baseline Results

#### Logistic Regression (Linear Baseline)
- **High accuracy**: Embeddings are linearly separable; complex models may overfit
- **Low accuracy**: Need more complex models or better embeddings

#### K-Nearest Neighbors (Geometric Baseline)
- **High accuracy**: Local geometric structure exists; embeddings preserve relationships
- **Low accuracy**: Global patterns more important than local neighborhoods

#### XGBoost (Gradient Boosting)
- **High accuracy**: Non-linear patterns present
- **Similar to LogReg**: Probably not much complexity to model

#### MLP (Neural Network)
- **Same as XGBoost**: Neural networks unlikely to help
- **Much better**: Worth exploring deeper architectures

### Feature Analysis

Don't assume embeddings are optimal. Analyze them:

```python
from src.visualization import EnsembleVisualizer

visualizer = EnsembleVisualizer()

# Visualize embedding structure
visualizer.plot_embedding_visualization(embeddings, labels, method='pca')
visualizer.plot_embedding_visualization(embeddings, labels, method='umap')

# Compute similarity within/between classes
from scipy.spatial.distance import cosine

normal_embeddings = embeddings[labels == 0]
abnormal_embeddings = embeddings[labels == 1]

# Within-class similarity (higher = better)
intra_normal = []
for i in range(min(100, len(normal_embeddings)-1)):
    for j in range(i+1, min(100, len(normal_embeddings))):
        sim = 1 - cosine(normal_embeddings[i], normal_embeddings[j])
        intra_normal.append(sim)

# Inter-class similarity (lower = better for separation)
inter_sim = []
for i in range(min(50, len(normal_embeddings))):
    for j in range(min(50, len(abnormal_embeddings))):
        sim = 1 - cosine(normal_embeddings[i], abnormal_embeddings[j])
        inter_sim.append(sim)

print(f"Intra-class similarity (Normal): {np.mean(intra_normal):.4f}")
print(f"Inter-class similarity: {np.mean(inter_sim):.4f}")
print(f"Separation ratio: {np.mean(intra_normal) / np.mean(inter_sim):.2f}")
```

---

## Ensemble Methods

### When to Use Each Method

#### Soft Voting
- **Use when**: Models have complementary strengths
- **Pros**: Simple, interpretable, no leakage risk
- **Cons**: Assumes equal model importance
- **Example**: 5 different model types with different biases

#### Weighted Voting
- **Use when**: Some models are clearly better
- **Pros**: Simple, learns optimal weights
- **Cons**: Could overfit if weights not validated
- **Example**: Best baseline is better, downweight others

#### Stacking
- **Use when**: Complex relationships between base models
- **Pros**: Can learn non-linear combinations
- **Cons**: Complex, risks leakage if done wrong
- **Example**: When weighted voting doesn't help

### Checking Ensemble Benefit

```python
from src.ensemble import DiversityMetrics

# Get predictions from all models for validation set
predictions_list = [all_predictions[model][fold] for model in models]
predictions_proba_list = [all_proba[model][fold] for model in models]

# Measure diversity
diversity = DiversityMetrics.compute_ensemble_diversity_report(
    predictions_list,
    predictions_proba_list,
    y_val
)

print(f"Average disagreement: {diversity['disagreement']:.4f}")
print(f"Q-statistic (pairwise): {diversity['q_statistic_mean']:.4f}")

# Rule of thumb:
# - disagreement > 0.2 suggests complementary models
# - disagreement < 0.1 suggests redundant models
# - If disagreement is low, ensemble won't help much
```

### When NOT to Use Ensembles

✗ All models have disagreement < 0.05 (too similar)  
✗ Best single model >> others (use just the best)  
✗ All models trained on same features (no diversity)  
✗ Too many models, too little data (overfitting risk)  

---

## Calibration for Medical AI

### Why Calibration Matters in Medical AI

Medical decisions require trustworthy confidence scores:

- **Overconfident model**: "95% abnormal" but actually uncertain → dangerous
- **Underconfident model**: "60% abnormal" but actually certain → missed diagnoses
- **Well-calibrated model**: Confidence matches accuracy → reliable for decision-making

### Calibration Workflow

```python
from src.calibration import TemperatureScaling, CalibrationAnalyzer

# CRITICAL: Use separate validation split for calibration
# Never calibrate on training data!

train_idx, full_val_idx = folds[0]
cal_idx = full_val_idx[:len(full_val_idx)//2]
test_idx = full_val_idx[len(full_val_idx)//2:]

X_train, X_cal, X_test = embeddings[train_idx], embeddings[cal_idx], embeddings[test_idx]
y_train, y_cal, y_test = labels[train_idx], labels[cal_idx], labels[test_idx]

# Train model on training set
model = BaselineModels.create_logistic_regression()
trainer.train_model(X_train, y_train, "model", model)

# Get predictions on calibration and test sets
y_pred_cal = trainer.predict_proba(X_cal, "model")
y_pred_test = trainer.predict_proba(X_test, "model")

# Fit calibrator on calibration set
calibrator = TemperatureScaling()
calibrator.fit(y_pred_cal, y_cal)

# Apply to test set
y_pred_test_calibrated = calibrator.predict_proba(y_pred_test)

# Verify improvement
ece_before = CalibrationAnalyzer.compute_expected_calibration_error(y_pred_test, y_test)
ece_after = CalibrationAnalyzer.compute_expected_calibration_error(y_pred_test_calibrated, y_test)

print(f"ECE: {ece_before:.4f} → {ece_after:.4f}")
print(f"Better calibration: {ece_before > ece_after}")
```

### Interpreting Calibration Results

**ECE = 0.05**
- Perfect: Model confidence matches accuracy

**ECE = 0.15**
- Acceptable: But consider calibration

**ECE = 0.30**
- Poor: Model is significantly miscalibrated

### Calibration Limitations

⚠️ Temperature scaling assumes confidence errors are uniform  
⚠️ Isotonic regression can overfit on small cal sets  
⚠️ Calibration doesn't improve ranking (AUROC), only confidence  
⚠️ If cal set is biased, calibration transfers bias to test  

---

## Statistical Rigor

### Cross-Validation Done Right

```python
from src.metrics import CrossValidationMetrics, BootstrapMetrics

# Compute metrics for each fold
fold_metrics = []
for fold_idx, (train_idx, val_idx) in enumerate(folds):
    # ... train and evaluate model ...
    metrics = compute_classification_metrics(y_val, y_pred, y_pred_proba)
    fold_metrics.append(metrics)

# Aggregate across folds
aggregated = CrossValidationMetrics.aggregate_fold_metrics(fold_metrics)

# Print with uncertainty
for metric, stats in aggregated.items():
    print(f"{metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")

# Compute bootstrap confidence intervals
def accuracy_fn(y_true, y_pred):
    return np.mean(y_true == y_pred)

# Use all val predictions combined
all_y_val = np.concatenate([...])  # From all folds
all_y_pred = np.concatenate([...])

bootstrap_stats = BootstrapMetrics.bootstrap_metric(
    all_y_val, all_y_pred,
    metric_fn=accuracy_fn,
    n_bootstrap=1000,
    ci=0.95
)

print(f"Accuracy: {bootstrap_stats['mean']:.4f}")
print(f"95% CI: [{bootstrap_stats['ci_lower']:.4f}, {bootstrap_stats['ci_upper']:.4f}]")
```

### Sample Size Requirements

The framework requires:
- **Minimum**: 50 unique files/patients
- **Recommended**: 100+ unique files/patients
- **Ideal**: 200+ unique files/patients (for reliable subgroup analysis)

With fewer samples:
- Increase CV folds? ❌ Only helps if folds are truly independent
- Reduce n_splits? ✓ Use n_splits=3 if needed
- Bootstrap? ✓ Always compute bootstrap CIs
- Add data? ✓ Best solution

### Significance Testing

The framework reports variability. For significance testing:

```python
from scipy import stats

# Compare two models
model_a_scores = [metrics['accuracy'] for metrics in fold_results['model_a']]
model_b_scores = [metrics['accuracy'] for metrics in fold_results['model_b']]

# Paired t-test (appropriate for CV)
t_stat, p_value = stats.ttest_rel(model_a_scores, model_b_scores)

if p_value < 0.05:
    print(f"Model B is significantly better (p={p_value:.4f})")
else:
    print(f"No significant difference (p={p_value:.4f})")
```

---

## Error Analysis

### Finding Patterns in Failures

```python
import pandas as pd

# Collect all errors across folds
errors_list = []

for fold_idx, (train_idx, val_idx) in enumerate(folds):
    y_val = labels[val_idx]
    y_pred = all_predictions['best_model'][fold_idx]
    y_pred_proba = all_proba['best_model'][fold_idx]
    
    # Get metadata for val set
    val_metadata = df.iloc[val_idx]
    
    # Find errors
    is_error = y_val != y_pred
    is_fp = (y_pred == 1) & (y_val == 0)  # False positive
    is_fn = (y_pred == 0) & (y_val == 1)  # False negative
    
    for idx in np.where(is_error)[0]:
        errors_list.append({
            'fold': fold_idx,
            'error_type': 'FP' if is_fp[idx] else 'FN',
            'true_label': y_val[idx],
            'pred_label': y_pred[idx],
            'confidence': y_pred_proba[idx].max(),
            'file': val_metadata.iloc[idx]['file_id'],
            'label_type': val_metadata.iloc[idx].get('label_source', 'unknown'),
        })

errors_df = pd.DataFrame(errors_list)

# Analyze error patterns
print("\nError Analysis")
print("=" * 70)
print(f"Total errors: {len(errors_df)} / {len(df[len(df)//5:])}")
print(f"False positives: {(errors_df['error_type'] == 'FP').sum()}")
print(f"False negatives: {(errors_df['error_type'] == 'FN').sum()}")

print("\nConfidence of errors:")
print(f"Mean confidence in errors: {errors_df['confidence'].mean():.4f}")
print(f"Max confidence in errors: {errors_df['confidence'].max():.4f}")

# Are certain files more error-prone?
print("\nMost error-prone files:")
print(errors_df['file'].value_counts().head(10))
```

### High-Uncertainty Samples

```python
from src.metrics import MetricsComputer

# Collect confidence scores
all_confidences = []
all_true_labels = []
all_predictions_list = []

for fold_idx in range(len(folds)):
    val_idx = folds[fold_idx][1]
    y_val = labels[val_idx]
    y_pred_proba = all_proba['best_model'][fold_idx]
    
    # Get confidence (max probability)
    confidence = np.max(y_pred_proba, axis=1)
    
    all_confidences.extend(confidence)
    all_true_labels.extend(y_val)
    all_predictions_list.extend(np.argmax(y_pred_proba, axis=1))

all_confidences = np.array(all_confidences)
all_true_labels = np.array(all_true_labels)

# Find high-uncertainty (low confidence) samples
low_conf_threshold = 0.75
low_conf_mask = all_confidences < low_conf_threshold

print(f"Samples with confidence < {low_conf_threshold}: {low_conf_mask.sum()} / {len(all_confidences)}")

# How accurate are low-confidence predictions?
correct_low_conf = np.mean(
    all_predictions_list[low_conf_mask] == all_true_labels[low_conf_mask]
)
correct_high_conf = np.mean(
    all_predictions_list[~low_conf_mask] == all_true_labels[~low_conf_mask]
)

print(f"Accuracy on high-confidence: {correct_high_conf:.4f}")
print(f"Accuracy on low-confidence: {correct_low_conf:.4f}")

# Recommendation: Flag low-confidence predictions for expert review
```

---

## Ethical AI Considerations

### Clinical Deployment Checklist

Before deploying any model:

- ✓ **External Validation**: Tested on independent dataset from different hospital/cohort
- ✓ **Demographic Analysis**: Performance verified across age, sex, comorbidities
- ✓ **Failure Mode Analysis**: Identified systematic errors and causes
- ✓ **Calibration**: Confidence scores properly calibrated for decision-making
- ✓ **Clinical Trial**: Compared against cardiologists; showed non-inferiority
- ✓ **Regulatory Approval**: FDA/CE marking obtained
- ✓ **Monitoring Plan**: Continuous performance tracking post-deployment
- ✓ **Expert Integration**: Designed for decision support, not autonomous diagnosis

### Model Card Completion

Always complete the model card with honest limitations:

```markdown
## Limitations

1. **Small dataset**: Only 50 patients; generalization unknown
2. **Unknown demographics**: No age/sex distribution; potential bias
3. **Unknown ground truth**: 20% of samples have uncertain labels
4. **No temporal modeling**: Ignores sequence of heart sounds
5. **No external validation**: Tested only on development set

## Risks

- May perform poorly on new patient populations
- Confidence scores may not be trustworthy
- Unknown failure modes
- Could perpetuate dataset biases
```

### Avoiding Common Pitfalls

❌ **Don't**: "Our model is 95% accurate, therefore it's ready for deployment"  
✓ **Do**: "On our dataset it's 95%, but we need external validation and clinical trials"

❌ **Don't**: Report single accuracy number without confidence intervals  
✓ **Do**: Report 95% ± 3% (mean ± std across folds)

❌ **Don't**: Train on all available data (no hold-out test set)  
✓ **Do**: Use proper cross-validation with grouped splitting

❌ **Don't**: Claim your ensemble is "better" without statistical testing  
✓ **Do**: Report p-values and confidence intervals for claims

---

## Common Pitfalls

### 1. Data Leakage

**Problem**: Windows from same patient appear in train and validation

**Solution**: Framework prevents this! Use `strategy="stratified_group"`

```python
# ❌ Wrong
folds = StratifiedKFold(n_splits=5).split(embeddings, labels)

# ✓ Correct
folds, _ = create_grouped_split(data_loader, strategy="stratified_group")
```

### 2. Optimistic Metrics

**Problem**: Reporting best-fold metrics instead of average

**Solution**: Framework aggregates across folds automatically

```python
# ❌ Wrong
print(f"Best accuracy: {max(fold_accs):.4f}")

# ✓ Correct
print(f"Mean accuracy: {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
```

### 3. Calibration Leakage

**Problem**: Calibrating on same data as training

**Solution**: Always split validation into calibration + test

```python
# ❌ Wrong
calibrator.fit(y_pred_train, y_train)

# ✓ Correct
cal_size = len(y_val) // 2
calibrator.fit(y_pred_val[:cal_size], y_val[:cal_size])
calibrated = calibrator.predict_proba(y_pred_val[cal_size:])
```

### 4. Unknown Label Mishandling

**Problem**: Ignoring uncertain labels without documenting strategy

**Solution**: Framework allows configuration, document your choice

```python
# Document why you exclude unknown labels
config.yaml:
  data:
    exclude_unknown: true  # Because labels represent different spectrum
```

### 5. Ensembles Without Diversity

**Problem**: Training similar models on same data

**Solution**: Check diversity before claiming ensemble helps

```python
disagreement = compute_disagreement([pred1, pred2, pred3])
if disagreement < 0.1:
    print("Warning: Low disagreement, ensemble unlikely to help")
```

---

## Advanced Customization

### Adding a Custom Baseline Model

```python
# 1. In src/baseline.py, add method to BaselineModels:

@staticmethod
def create_random_forest(
    n_estimators: int = 100,
    max_depth: int = 10,
    random_state: int = 42
):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )

# 2. Add to create_all_baselines():
models['random_forest'] = BaselineModels.create_random_forest()

# 3. Update config.yaml:
models:
  baselines: [logistic_regression, linear_svm, knn, xgboost, mlp, random_forest]
```

### Custom Splitting Strategy

```python
# In src/splits.py, add new method:

class LeakagePreventionSplitter:
    def custom_split(self, groups, n_splits=5):
        """Custom splitting strategy."""
        # Your logic here
        pass

# Use in experiments:
splitter = LeakagePreventionSplitter()
folds = splitter.custom_split(groups)
```

### Custom Metric

```python
# In src/metrics.py:

@staticmethod
def compute_custom_metric(y_true, y_pred):
    """Your metric here."""
    value = ...
    return value

# Use in evaluation:
custom_value = MetricsComputer.compute_custom_metric(y_true, y_pred)
```

---

## Performance Optimization

### For Large Datasets (1000+ samples, 100+ patients)

1. **Reduce folds**: `n_splits: 3` instead of 5
2. **Skip expensive baselines**: Remove MLP if time-limited
3. **Parallel CV**: Framework uses `n_jobs=-1` when available
4. **Disable visualization**: `generate_plots: false` in config

### For Limited Memory

1. **Process one fold at a time**: Framework does this by default
2. **Reduce ensemble size**: Use 3 models instead of 5
3. **Skip embedding viz**: Takes more memory if dataset large
4. **Use PCA not UMAP**: UMAP uses more memory

### Profiling Experiment

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# Run experiment
framework.run_full_experiment()

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(10)  # Top 10 slowest functions
```

---

## Documentation & Publication

### Required Documentation

For any ML model in biomedical applications:

1. **README**: How to run, what to expect
2. **Model Card**: Limitations, performance, bias risks
3. **Technical Report**: Detailed analysis, baselines, failure modes
4. **Configuration**: All hyperparameters documented
5. **Tests**: Validation of critical components
6. **Code**: Clean, commented, reproducible

### Publishing Results

Standard sections:

```markdown
## Methods
- Data: {dataset}, {n_samples} samples, {n_patients} patients
- Splitting: {n_splits}-fold grouped cross-validation
- Baselines: {model list}
- Ensemble: {ensemble method}
- Calibration: {method used}

## Results
- Table: Baseline metrics (mean ± std, 95% CI)
- Table: Ensemble vs best baseline
- Figure: ROC curves
- Figure: Calibration curves
- Table: Cross-fold variance

## Limitations
- {limitation 1}
- {limitation 2}
- {limitation 3}

## Conclusion
- {finding 1}
- {finding 2}
- Future work: {suggested direction}
```

---

## Final Checklist

Before claiming your model is "ready":

- ✓ Baselines established (LogReg, KNN, XGBoost)
- ✓ No data leakage (grouped splitting verified)
- ✓ Cross-validation metrics reported (mean ± std)
- ✓ Calibration analyzed and documented
- ✓ Error analysis completed
- ✓ Ensemble diversity confirmed
- ✓ Model card completed
- ✓ Technical report written
- ✓ Code reproducible and tested
- ✓ Limitations clearly stated
- ✓ Ethical considerations discussed
- ✓ External validation planned or completed

---

**Remember**: In biomedical AI, rigorous validation is not optional—it's a professional and ethical responsibility. Use this framework to do the right kind of science.

Happy experimenting! 🧬🔬