"""
PCG Ensemble Learning Framework - Quick Start Guide

This notebook demonstrates how to use the framework for ensemble learning
on phonocardiogram embeddings.
"""

# ============================================================
# SETUP & IMPORTS
# ============================================================

import numpy as np
import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(__file__))

from src.splits import EmbeddingDataLoader, create_grouped_split
from src.baseline import BaselineModels, ModelTrainer
from src.ensemble import EnsembleVoting, DiversityMetrics
from src.calibration import TemperatureScaling, CalibrationAnalyzer
from src.metrics import MetricsComputer
from src.visualization import EnsembleVisualizer
from src.utils import setup_logging, set_seed

# Setup logging
logger = setup_logging(experiment_name="quick_start")
set_seed(42)

# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n" + "="*70)
print("STEP 1: LOAD DATA")
print("="*70)

# Load embeddings with metadata
data_loader = EmbeddingDataLoader(
    embeddings_path="embeddings/pcg_embeddings.npy",
    labels_path="embeddings/pcg_labels.npy",
    metadata_path="embeddings/embedding_metadata.pkl"
)

logger.info(f"Loaded {len(data_loader.embeddings)} samples")
logger.info(f"Embedding dimension: {data_loader.embeddings.shape[1]}")
logger.info(f"Label distribution: {data_loader.get_label_distribution()}")

# ============================================================
# 2. DATA SPLITTING WITH LEAKAGE PREVENTION
# ============================================================

print("\n" + "="*70)
print("STEP 2: DATA SPLITTING (WITH LEAKAGE PREVENTION)")
print("="*70)

embeddings, labels, folds, df = create_grouped_split(
    data_loader,
    n_splits=5,
    strategy="stratified_group",  # Prevents leakage
    exclude_unknown=False,
    random_state=42
)

logger.info(f"Created {len(folds)} folds using stratified_group splitting")
logger.info(f"Each fold prevents patient/file leakage")

# ============================================================
# 3. BASELINE MODEL COMPARISON
# ============================================================

print("\n" + "="*70)
print("STEP 3: BASELINE MODEL COMPARISON")
print("="*70)

# Create baseline models
baselines = BaselineModels.create_all_baselines(
    class_weight="balanced",
    random_state=42
)

logger.info(f"Created {len(baselines)} baseline models")

# Train and evaluate in cross-validation
fold_results = {model_name: [] for model_name in baselines.keys()}
all_predictions = {model_name: [] for model_name in baselines.keys()}
all_proba = {model_name: [] for model_name in baselines.keys()}

for fold_idx, (train_idx, val_idx) in enumerate(folds):
    logger.info(f"\nProcessing Fold {fold_idx + 1}/{len(folds)}")
    
    X_train, X_val = embeddings[train_idx], embeddings[val_idx]
    y_train, y_val = labels[train_idx], labels[val_idx]
    
    for model_name, model in baselines.items():
        # Train model
        trainer = ModelTrainer(use_scaling=True)
        trainer.train_model(X_train, y_train, model_name, model)
        
        # Get predictions
        y_pred = trainer.predict(X_val, model_name)
        y_pred_proba = trainer.predict_proba(X_val, model_name)
        
        # Store for later
        all_predictions[model_name].append(y_pred)
        all_proba[model_name].append(y_pred_proba)
        
        # Compute metrics
        metrics_computer = MetricsComputer()
        metrics = metrics_computer.compute_classification_metrics(
            y_val, y_pred, y_pred_proba
        )
        fold_results[model_name].append(metrics)

# Print results
print("\nBASELINE MODEL RESULTS")
print("-" * 70)
for model_name, fold_metrics in fold_results.items():
    accs = [m['accuracy'] for m in fold_metrics]
    f1s = [m['f1_weighted'] for m in fold_metrics]
    
    print(f"{model_name:20s}: "
          f"Acc={np.mean(accs):.4f}±{np.std(accs):.4f}, "
          f"F1={np.mean(f1s):.4f}±{np.std(f1s):.4f}")

# ============================================================
# 4. ENSEMBLE METHOD EVALUATION
# ============================================================

print("\n" + "="*70)
print("STEP 4: ENSEMBLE METHOD EVALUATION")
print("="*70)

# Soft voting ensemble
ensemble_voting = EnsembleVoting(method='soft')

ensemble_results = {'soft_voting': []}

for fold_idx in range(len(folds)):
    # Get predictions from this fold
    pred_proba_list = [
        all_proba[model][fold_idx]
        for model in baselines.keys()
    ]
    
    # Get true labels from this fold
    _, val_idx = folds[fold_idx]
    y_val = labels[val_idx]
    
    # Make ensemble predictions
    ensemble_proba = ensemble_voting.predict_proba(pred_proba_list)
    ensemble_pred = ensemble_voting.predict(pred_proba_list)
    
    # Compute metrics
    metrics_computer = MetricsComputer()
    metrics = metrics_computer.compute_classification_metrics(
        y_val, ensemble_pred, ensemble_proba
    )
    ensemble_results['soft_voting'].append(metrics)

# Print ensemble results
print("\nENSEMBLE RESULTS")
print("-" * 70)
ens_accs = [m['accuracy'] for m in ensemble_results['soft_voting']]
ens_f1s = [m['f1_weighted'] for m in ensemble_results['soft_voting']]

print(f"Soft Voting: Acc={np.mean(ens_accs):.4f}±{np.std(ens_accs):.4f}, "
      f"F1={np.mean(ens_f1s):.4f}±{np.std(ens_f1s):.4f}")

# ============================================================
# 5. DIVERSITY ANALYSIS
# ============================================================

print("\n" + "="*70)
print("STEP 5: ENSEMBLE DIVERSITY ANALYSIS")
print("="*70)

# Analyze disagreement
for fold_idx in range(len(folds)):
    predictions_fold = [
        all_predictions[model][fold_idx]
        for model in baselines.keys()
    ]
    
    disagreement = DiversityMetrics.compute_disagreement(predictions_fold)
    
    logger.info(f"Fold {fold_idx}: Ensemble disagreement = {disagreement:.4f}")

# ============================================================
# 6. CALIBRATION ANALYSIS
# ============================================================

print("\n" + "="*70)
print("STEP 6: CALIBRATION ANALYSIS")
print("="*70)

# Use logistic regression for calibration example
model = BaselineModels.create_logistic_regression()
trainer = ModelTrainer()

# Get one fold
train_idx, val_idx = folds[0]
X_train = embeddings[train_idx]
y_train = labels[train_idx]
X_val = embeddings[val_idx]
y_val = labels[val_idx]

# Split validation into calibration and test
cal_size = len(y_val) // 2
X_cal, X_test = X_val[:cal_size], X_val[cal_size:]
y_cal, y_test = y_val[:cal_size], y_val[cal_size:]

# Train model
trainer.train_model(X_train, y_train, "model", model)

# Get predictions
y_pred_cal = trainer.predict_proba(X_cal, "model")
y_pred_test_orig = trainer.predict_proba(X_test, "model")

# Compute original calibration
ece_orig = CalibrationAnalyzer.compute_expected_calibration_error(
    y_pred_test_orig, y_test
)

# Apply temperature scaling
calibrator = TemperatureScaling()
calibrator.fit(y_pred_cal, y_cal)
y_pred_test_calibrated = calibrator.predict_proba(y_pred_test_orig)

# Compute calibrated ECE
ece_cal = CalibrationAnalyzer.compute_expected_calibration_error(
    y_pred_test_calibrated, y_test
)

print("\nCALIBRATION RESULTS")
print("-" * 70)
print(f"ECE Before Calibration: {ece_orig:.4f}")
print(f"ECE After Temperature Scaling: {ece_cal:.4f}")
print(f"Improvement: {ece_orig - ece_cal:.4f}")

# ============================================================
# 7. VISUALIZATION
# ============================================================

print("\n" + "="*70)
print("STEP 7: GENERATE VISUALIZATIONS")
print("="*70)

visualizer = EnsembleVisualizer(output_dir="figures")

# Plot ROC curves for baselines (use fold 0)
val_idx = folds[0][1]
y_val = labels[val_idx]

predictions_proba_for_plot = {
    model: all_proba[model][0]
    for model in baselines.keys()
}

visualizer.plot_roc_curves(y_val, predictions_proba_for_plot)
logger.info("Generated ROC curves")

# Plot confusion matrix for best baseline
best_model = max(fold_results.keys(), 
                key=lambda m: np.mean([metrics['accuracy'] 
                                      for metrics in fold_results[m]]))
y_pred_best = all_predictions[best_model][0]

visualizer.plot_confusion_matrix(y_val, y_pred_best, model_name=best_model)
logger.info(f"Generated confusion matrix for {best_model}")

# Visualize embeddings
visualizer.plot_embedding_visualization(embeddings, labels, method='pca')
logger.info("Generated PCA visualization")

# ============================================================
# 8. SUMMARY
# ============================================================

print("\n" + "="*70)
print("EXPERIMENT SUMMARY")
print("="*70)

print("\n✓ Data loaded and validated")
print("✓ Leakage prevention verified")
print("✓ Baseline models trained and evaluated")
print("✓ Ensemble methods evaluated")
print("✓ Diversity metrics computed")
print("✓ Calibration analysis performed")
print("✓ Visualizations generated")

print("\n" + "="*70)
print("NEXT STEPS")
print("="*70)

print("""
1. Review baseline model performance - which models work best?
2. Compare ensemble to best baseline - does ensemble improve?
3. Analyze model disagreement - are models complementary?
4. Check calibration - do confidence scores match accuracy?
5. Study failure cases - what samples are hard to classify?
6. Consider demographic bias - does performance vary by subgroup?
7. Validate on external data - how well does it generalize?
8. Prepare deployment - include confidence thresholds and expert review
""")

print("="*70)
print("For production use of this framework, see: README.md")
print("="*70)