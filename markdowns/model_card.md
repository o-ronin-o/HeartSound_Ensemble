# Model Card: PCG Classification Ensemble

*A standardized template for documenting machine learning models in biomedical applications.*

---

## Model Details

### Model Description

**Summary**: An ensemble of machine learning models for binary classification of phonocardiogram (PCG) recordings as Normal or Abnormal.

**Model Type**: Ensemble (Soft Voting / Weighted Voting / Stacking)

**Base Models**:
- Logistic Regression
- Linear SVM
- K-Nearest Neighbors
- XGBoost
- Multi-layer Perceptron

**Input**: TS2Vec embeddings (dimension: {embedding_dim}) derived from PCG audio windows

**Output**: Binary classification (Normal/Abnormal) with confidence scores

**Framework**: PCG Ensemble Learning Framework v1.0

### Technical Specifications

- **Embedding Method**: TS2Vec with mean+max pooling
- **Model Size**: {model_size_mb} MB
- **Inference Time**: {inference_time_ms} ms per sample
- **Computational Requirements**: CPU-based, no GPU required

---

## Intended Use

### Primary Use Cases

✓ **Research**: Understanding ensemble methods for PCG classification  
✓ **Benchmarking**: Comparison baseline for new methods  
✓ **Prototyping**: Development of PCG screening algorithms  

### NOT Suitable For

✗ **Clinical Diagnosis**: Do not use for independent clinical decision-making  
✗ **Regulatory Submission**: Requires extensive validation  
✗ **Real-World Deployment**: Without clinical validation and oversight  

### Context & Domain

**Domain**: Cardiology / Cardiac Health  
**Task**: Phonocardiogram binary classification  
**Users**: Researchers, ML engineers, healthcare technologists  
**Clinical Context**: Potential screening tool for abnormal heart sounds  

---

## Data

### Dataset

**Source**: {dataset_name}  
**Size**: {n_total} total samples from {n_unique_files} unique recordings  
**Splits**: {n_splits}-fold cross-validation with grouped splitting  

**Label Distribution**:
- Normal: {n_normal} ({pct_normal}%)
- Abnormal: {n_abnormal} ({pct_abnormal}%)
- Unknown: {n_unknown} ({pct_unknown}%)

### Data Characteristics

**Temporal Structure**: 
- Windows extracted from continuous PCG signals
- Windows from same recording grouped together (no leakage)
- Temporal dependencies between windows preserved

**Audio Processing**:
- Preprocessed into TS2Vec embeddings
- Mean + Max pooling concatenation
- Dimensionality: {embedding_dim}

### Data Collection & Preprocessing

**Collection Method**: {collection_method}  
**Preprocessing**: TS2Vec encoding with standard pooling  
**Validation Strategy**: Grouped K-fold (prevents patient leakage)  

### Known Issues & Limitations

1. **Unknown Labels**: {pct_unknown}% of samples have uncertain ground truth
2. **Small Dataset**: Only {n_unique_files} unique recordings
3. **Unknown Demographics**: No age, sex, or other demographic information available
4. **Potential Bias**: Unknown if dataset is representative of general population
5. **Temporal Correlation**: Windows from same recording are not independent

---

## Model Performance

### Overall Metrics

| Metric | Value | 95% CI |
|--------|-------|--------|
| Accuracy | {accuracy} | [{acc_ci_lower}, {acc_ci_upper}] |
| F1 (Weighted) | {f1_weighted} | [{f1_ci_lower}, {f1_ci_upper}] |
| F1 (Macro) | {f1_macro} | [{f1m_ci_lower}, {f1m_ci_upper}] |
| AUROC | {auroc} | [{auc_ci_lower}, {auc_ci_upper}] |
| AUPRC | {auprc} | [{prc_ci_lower}, {prc_ci_upper}] |

### Class-Specific Performance

**Normal Class**:
- Precision: {normal_precision}
- Recall: {normal_recall}
- Specificity: {specificity}

**Abnormal Class**:
- Precision: {abnormal_precision}
- Recall: {abnormal_recall}
- Sensitivity: {sensitivity}

### Calibration

**Expected Calibration Error (ECE)**: {ece}  
**Calibration Method Applied**: {calibration_method}  
**Post-Calibration ECE**: {ece_post}

**Interpretation**: Model predictions are {calibration_status} (well/under/over-calibrated).

### Cross-Validation Stability

| Metric | Mean ± Std | CV (%) |
|--------|-----------|--------|
| Accuracy | {acc_mean} ± {acc_std} | {acc_cv}% |
| F1 | {f1_mean} ± {f1_std} | {f1_cv}% |
| AUROC | {auc_mean} ± {auc_std} | {auc_cv}% |

High CV% indicates unstable performance across different data splits.

---

## Limitations

### Technical Limitations

1. **Window-Level Only**: Metrics computed per window, not per patient
2. **No Patient Aggregation**: Multiple predictions per patient not aggregated
3. **No Temporal Sequence**: Ignores temporal relationships between windows
4. **Fixed Embeddings**: Cannot adapt to new PCG recording styles
5. **No Uncertainty Quantification**: Confidence scores are calibration-based, not Bayesian

### Demographic Limitations

**Unknown Demographics**: No information on:
- Patient age distribution
- Sex/gender distribution
- Ethnic composition
- Comorbidities
- Medication use
- Recording conditions

**Risk**: Model performance may vary across demographic subgroups (not measured).

### Data Limitations

1. **Small Dataset**: {n_unique_files} unique patients may not represent general population
2. **Unknown Collection Methodology**: How were normals vs abnormals selected?
3. **Unclear Ground Truth**: {pct_unknown}% labeled as uncertain
4. **No External Validation**: Tested only on development set
5. **Temporal Correlation**: Windows from same patient are not independent

### Methodological Limitations

1. **Embedding Dependency**: Entirely dependent on TS2Vec quality
2. **No Ensemble Diversity Metrics**: Could better understand why ensemble helps
3. **Limited Hyperparameter Tuning**: Models used default/simple hyperparameters
4. **No Sensitivity Analysis**: Unknown which features drive decisions
5. **No Failure Case Analysis**: Limited understanding of systematic errors

---

## Considerations for Use

### Risk Assessment

**Risk Level**: MEDIUM (research only, not clinical)

**Key Risks**:
- ⚠️ Model may not generalize to new patient populations
- ⚠️ Uncertain labels ({pct_unknown}%) not addressed
- ⚠️ Unknown demographic biases
- ⚠️ Window-level predictions not aggregated
- ⚠️ No clinical validation performed

### Ethical Considerations

1. **Fairness**: Unknown if performance is equitable across demographics
2. **Transparency**: Ensemble makes interpretability challenging
3. **Accountability**: Clear who is responsible if model fails
4. **Consent**: Patients consented for data collection only, not ML use
5. **Autonomy**: Model should inform, not replace, clinical judgment

### Recommended Mitigations

✓ Use model as research/development tool only  
✓ Do not deploy without clinical validation  
✓ Always pair with expert review  
✓ Collect demographic metadata for bias analysis  
✓ Implement confidence thresholds for high-risk cases  
✓ Maintain comprehensive audit logs  
✓ Regularly monitor for performance drift  

---

## Training & Evaluation Methodology

### Training Process

**Data Split**:
- Grouped K-Fold: {n_splits} folds
- Prevents leakage: Windows from same recording don't cross folds
- Stratified: Maintains class balance in each fold

**Class Imbalance Handling**: {imbalance_strategy}

**Hyperparameters**: See `configs/default_config.yaml`

**Training Time**: {training_hours} hours on {hardware_spec}

### Evaluation Methodology

**Cross-Validation**: {n_splits}-fold grouped cross-validation  
**Evaluation Metrics**: Accuracy, F1, AUROC, AUPRC, sensitivity, specificity  
**Calibration**: Temperature scaling and isotonic regression  
**Uncertainty**: Ensemble disagreement and entropy  

**Important**: Evaluation metrics reflect *cross-validation performance*, not generalization to truly unseen data (external validation needed).

### Hyperparameter Tuning

**Tuning Method**: {tuning_method}  
**Tuning Data**: {tuning_data}  
**Selected Hyperparameters**: {hyperparameters}

---

## Comparison to Baselines

| Method | Accuracy | F1 | AUROC |
|--------|----------|-----|-------|
| Logistic Regression | {logreg_acc} | {logreg_f1} | {logreg_auc} |
| Linear SVM | {svm_acc} | {svm_f1} | {svm_auc} |
| KNN | {knn_acc} | {knn_f1} | {knn_auc} |
| XGBoost | {xgb_acc} | {xgb_f1} | {xgb_auc} |
| MLP | {mlp_acc} | {mlp_f1} | {mlp_auc} |
| **Ensemble** | **{ensemble_acc}** | **{ensemble_f1}** | **{ensemble_auc}** |

**Finding**: {baseline_comparison_interpretation}

---

## Quantitative Analyses

### Error Analysis

**False Positive Rate**: {fpr}  
**False Negative Rate**: {fnr}  

**Common Failure Modes**:
1. {failure_1}
2. {failure_2}
3. {failure_3}

### Disagreement Analysis

**Average Ensemble Disagreement**: {disagreement_score}  
**Correlation Between Models**: {avg_correlation}  

**Interpretation**: {disagreement_interpretation}

### Uncertainty Analysis

**Samples with High Uncertainty (confidence < 0.75)**: {high_uncertainty_pct}%  
**Entropy Distribution**: {entropy_stats}  

---

## Reproducibility & Artifacts

### Reproducibility

**Random Seeds**: Fixed at {random_state} for deterministic results  
**Code Repository**: {repo_url}  
**Framework Version**: PCG Ensemble Learning Framework v1.0  

**To Reproduce**:
```bash
python run_experiments.py --config configs/default_config.yaml --random-state {random_state}
```

### Artifact Storage

**Saved Artifacts**:
- ✓ Model predictions
- ✓ Fold metrics
- ✓ Calibration curves
- ✓ Embeddings visualization
- ✓ Configuration (YAML)
- ✓ Full experimental log

**Storage Format**: 
- Predictions: NumPy arrays
- Metrics: JSON
- Visualizations: PNG (300 DPI)

---

## Potential Improvements

### Short-term (1-3 months)

1. Hyperparameter optimization (Bayesian search)
2. Per-patient aggregation pipeline
3. Demographic subgroup analysis (if data available)
4. Extended error analysis
5. Feature importance analysis

### Medium-term (3-6 months)

1. Fine-tune embeddings on task-specific data
2. Implement Bayesian deep learning for uncertainty
3. Collect and validate on external dataset
4. Clinical trial with cardiologists
5. Failure mode and effects analysis (FMEA)

### Long-term (6+ months)

1. FDA submission for clinical device
2. Deployment in clinical workflow
3. Continuous monitoring and retraining
4. Fairness and bias audits
5. Regulatory compliance (HIPAA, GDPR)

---

## Contact & Support

**Model Developer**: {developer_name}  
**Organization**: {organization}  
**Contact Email**: {contact_email}  
**Documentation**: {docs_url}  

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | {date} | Initial release (research only) |

---

## License & Attribution

**License**: MIT  
**Citation**: See README.md  
**Acknowledgments**: PCG Ensemble Learning Framework

---

**Last Updated**: {last_updated}  
**Next Review Date**: {next_review_date}

*This model card should be updated regularly, especially after retraining or deployment. Maintain version control and document all changes.*