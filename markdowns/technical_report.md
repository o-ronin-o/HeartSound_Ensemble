# Technical Report: PCG Ensemble Learning Framework

**Date**: {date}  
**Experiment**: {experiment_id}  
**Configuration**: {config_path}  

---

## Executive Summary

This technical report documents a systematic evaluation of ensemble learning methods for phonocardiogram (PCG) classification using precomputed TS2Vec embeddings. The analysis focuses on empirical performance comparison, model calibration, and uncertainty quantification.

**Key Findings**:
- {finding_1}
- {finding_2}
- {finding_3}

---

## 1. Experimental Setup

### 1.1 Dataset Characteristics

- **Total Samples**: {n_samples}
- **Unique Patients/Files**: {n_unique_files}
- **Label Distribution**:
  - Normal: {n_normal} ({pct_normal}%)
  - Abnormal: {n_abnormal} ({pct_abnormal}%)
  - Unknown: {n_unknown} ({pct_unknown}%)
- **Embedding Dimension**: {embedding_dim}
- **Embedding Source**: TS2Vec with mean+max pooling

### 1.2 Data Splitting Strategy

**Method**: {split_strategy}

**Rationale**: 
- Prevents data leakage (critical for biomedical AI)
- Windows from same recording never appear in both train and validation
- Maintains class balance (StratifiedGroupKFold)

**Validation**:
- ✓ No shared file IDs between folds
- ✓ No metadata overlap
- ✓ Proper group separation confirmed

**Limitation**: Temporal correlation between windows from the same recording remains (intentional to prevent leakage).

### 1.3 Unknown Label Handling

**Strategy**: {unknown_strategy}

**Rationale**: {unknown_rationale}

---

## 2. Baseline Model Performance

### 2.1 Individual Baseline Models

| Model | Accuracy | Precision | Recall | F1 (Weighted) | AUROC | AUPRC |
|-------|----------|-----------|--------|---------------|-------|-------|
| {model_1} | {acc_1}±{std_1} | {prec_1}±{std_1} | {rec_1}±{std_1} | {f1_1}±{std_1} | {auc_1}±{std_1} | {prc_1}±{std_1} |
| {model_2} | {acc_2}±{std_2} | {prec_2}±{std_2} | {rec_2}±{std_2} | {f1_2}±{std_2} | {auc_2}±{std_2} | {prc_2}±{std_2} |
| ... | ... | ... | ... | ... | ... | ... |

### 2.2 Model Analysis

**Best Performing Baseline**: {best_model}
- **Accuracy**: {best_acc}
- **F1 Score**: {best_f1}
- **AUROC**: {best_auroc}

**Observations**:
1. {observation_1}
2. {observation_2}
3. {observation_3}

**Linear Separability**: 
- Logistic Regression achieved {logreg_acc} accuracy
- Suggests {linear_sep_assessment}

**Geometric Structure**:
- KNN with k=5 achieved {knn_acc} accuracy
- Indicates {geometric_assessment}

---

## 3. Ensemble Learning Analysis

### 3.1 Ensemble Methods Evaluated

1. **Soft Voting**: Average probability predictions
2. **Weighted Voting**: Learned optimal model weights
3. **Stacking**: Meta-learner on base model outputs (with OOF predictions)

### 3.2 Ensemble Performance

| Method | Accuracy | F1 (Weighted) | AUROC | Improvement |
|--------|----------|---------------|-------|-------------|
| Best Baseline | {baseline_acc} | {baseline_f1} | {baseline_auc} | - |
| Soft Voting | {soft_acc}±{soft_std} | {soft_f1}±{soft_std} | {soft_auc}±{soft_std} | {soft_imp}% |
| Weighted Voting | {weighted_acc}±{weighted_std} | {weighted_f1}±{weighted_std} | {weighted_auc}±{weighted_std} | {weighted_imp}% |
| Stacking | {stack_acc}±{stack_std} | {stack_f1}±{stack_std} | {stack_auc}±{stack_std} | {stack_imp}% |

### 3.3 Diversity Metrics

**Ensemble Disagreement Score**: {disagreement}
- Higher values indicate more diversity
- {disagreement_interpretation}

**Average Pairwise Q-Statistic**: {q_stat}
- Negative Q suggests complementary errors
- {q_interpretation}

**Prediction Correlation**: {pred_corr}
- Lower correlation indicates more independence
- {corr_interpretation}

### 3.4 Ensemble Analysis

**Conclusion**: 
{ensemble_conclusion}

---

## 4. Calibration Analysis

### 4.1 Expected Calibration Error (ECE)

**Before Calibration**:
- ECE: {ece_before}
- MCE: {mce_before}
- Brier Score: {brier_before}

**After Temperature Scaling**:
- ECE: {ece_temp}
- Improvement: {ece_improvement_temp}

**After Isotonic Regression**:
- ECE: {ece_isotonic}
- Improvement: {ece_improvement_isotonic}

### 4.2 Calibration Assessment

**Finding**: Models are {calibration_status} (under/over/well-calibrated)

**Recommendation**: 
- Use {recommended_calibration_method} for deployment
- {calibration_recommendation}

---

## 5. Uncertainty Quantification

### 5.1 Confidence Distributions

**Normal Class Confidence**: 
- Mean: {normal_conf_mean}
- Std: {normal_conf_std}

**Abnormal Class Confidence**: 
- Mean: {abnormal_conf_mean}
- Std: {abnormal_conf_std}

### 5.2 High-Uncertainty Samples

**Percentage of Samples with Confidence < 0.75**: {high_uncertainty_pct}%

**Characteristics of Uncertain Samples**: 
{uncertainty_characteristics}

### 5.3 Disagreement Analysis

**Average Ensemble Disagreement**: {ensemble_disagreement}
- Samples with model disagreement: {disagreement_samples}%
- {disagreement_interpretation}

---

## 6. Embedding Geometry

### 6.1 Visualization

**PCA/UMAP Analysis**:
- {pca_finding_1}
- {pca_finding_2}

**Class Separability**: {separability_assessment}

### 6.2 Similarity Analysis

**Intra-class Similarity (Normal)**: {intra_sim_normal}
**Intra-class Similarity (Abnormal)**: {intra_sim_abnormal}
**Inter-class Similarity**: {inter_sim}

**Assessment**: {similarity_assessment}

---

## 7. Error Analysis

### 7.1 Misclassification Patterns

**False Positives** (Normal predicted as Abnormal):
- Count: {fp_count}
- Percentage: {fp_pct}%
- Characteristics: {fp_characteristics}

**False Negatives** (Abnormal predicted as Normal):
- Count: {fn_count}
- Percentage: {fn_pct}%
- Characteristics: {fn_characteristics}

### 7.2 Confusion Matrix Analysis

```
                 Predicted Normal | Predicted Abnormal
Actual Normal          {tn}       |       {fp}
Actual Abnormal        {fn}       |       {tp}
```

- **Sensitivity (TPR)**: {sensitivity}
- **Specificity (TNR)**: {specificity}

### 7.3 Class-Specific Performance

| Metric | Normal | Abnormal |
|--------|--------|----------|
| Precision | {normal_prec} | {abnormal_prec} |
| Recall | {normal_rec} | {abnormal_rec} |
| F1 | {normal_f1} | {abnormal_f1} |

---

## 8. Statistical Significance

### 8.1 Cross-Validation Variance

**Metric Stability Across Folds**:

| Metric | Mean | Std | CV (%) |
|--------|------|-----|--------|
| Accuracy | {acc_mean} | {acc_std} | {acc_cv} |
| F1 | {f1_mean} | {f1_std} | {f1_cv} |
| AUROC | {auc_mean} | {auc_std} | {auc_cv} |

**Interpretation**: {variance_interpretation}

### 8.2 Bootstrap Confidence Intervals (95%)

**Best Model Accuracy**:
- Mean: {bootstrap_mean}
- 95% CI: [{ci_lower}, {ci_upper}]

---

## 9. Model Limitations

1. **Leakage Concerns**: While grouped splitting prevents leakage, temporal correlation between windows from the same recording remains.

2. **Window-Level Evaluation**: Current metrics are per-window. Per-patient aggregation could change conclusions.

3. **Small Dataset**: With {n_unique_files} unique files, generalization to new patients is uncertain.

4. **Unknown Labels**: {unknown_count} samples with uncertain labels ({unknown_pct}%) excluded from evaluation.

5. **Embedding Dependency**: Model performance is entirely dependent on TS2Vec embedding quality. No exploration of alternative embeddings.

6. **Binary Classification**: Framework assumes binary Normal/Abnormal distinction. Does not handle intermediate severity levels.

7. **No Temporal Modeling**: Ignores sequential structure of PCG signals.

---

## 10. Ethical & Clinical Considerations

### 10.1 Clinical Deployment Limitations

**Do NOT use this model for clinical diagnosis without**:
1. Validation on independent, diverse datasets
2. Clinical trials with licensed cardiologists
3. Regulatory approval (FDA/CE marking)
4. Integration with clinical decision support (not autonomous)
5. Comprehensive adverse event tracking

### 10.2 Bias & Fairness Risks

- **Demographic Bias**: No demographic metadata provided; cannot assess subgroup performance
- **Dataset Bias**: Unknown data collection methodology; may not represent general population
- **Embedding Bias**: TS2Vec embeddings may encode biases from training data

### 10.3 Uncertainty Communication

**For deployment**:
- Always report confidence alongside predictions
- Flag high-uncertainty cases for expert review
- Never present ensemble disagreement as "confidence"
- Include calibration metrics in reports

---

## 11. Reproducibility Notes

### 11.1 Software Environment

```
Python: {python_version}
NumPy: {numpy_version}
Scikit-learn: {sklearn_version}
XGBoost: {xgboost_version}
```

### 11.2 Random Seeds

- Experiment seed: {random_state}
- All results are deterministic given this seed

### 11.3 Computational Resources

- Training time: {training_time}
- Inference time per sample: {inference_time}
- Memory usage: {memory_usage}

---

## 12. Future Work & Extensions

### 12.1 Immediate Extensions

1. **Per-Patient Aggregation**: Group window predictions by patient
2. **Alternative Embeddings**: Try other representation learning methods
3. **Hyperparameter Optimization**: Systematic tuning of baseline models
4. **Multi-Class Extension**: Support for severity levels

### 12.2 Advanced Methods

1. **Temporal Modeling**: LSTM/Transformer on raw PCG features
2. **Transfer Learning**: Fine-tune embeddings on task-specific data
3. **Bayesian Deep Learning**: Uncertainty quantification
4. **Confidence Learning**: Handle noisy/uncertain labels

### 12.3 Clinical Validation

1. **Independent Dataset**: Test on held-out external data
2. **Clinical Trials**: Compare against cardiologists
3. **Subgroup Analysis**: Performance across demographics
4. **Failure Mode Analysis**: Understand systematic errors

---

## 13. Conclusions

### Summary of Findings

1. {conclusion_1}
2. {conclusion_2}
3. {conclusion_3}

### Recommendations

**For Research**:
{research_recommendation}

**For Deployment** (if applicable):
{deployment_recommendation}

**For Next Steps**:
{next_steps_recommendation}

---

## References

1. Yue et al. "TS2Vec: Towards Universal Representation for Time Series"
2. Guo et al. "On Calibration of Modern Neural Networks"
3. Demšar et al. "Statistical Comparisons of Classifiers over Multiple Data Sets"
4. Goodman et al. "European Union Regulations on Algorithmic Decision-Making"

---

**Report Generated**: {generation_time}  
**Framework Version**: 1.0  
**Contact**: {contact_email}