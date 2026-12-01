# Machine Learning Based Employee Attrition Prediction and Risk Scoring System

## Abstract

This project compares four classifiers on the IBM HR Analytics sample dataset using a stratified training/validation/test protocol. Five-fold cross-validation on the training portion selected class-weighted Logistic Regression using the mean of F1, attrition recall, ROC-AUC, and PR-AUC. Final evaluation on the untouched 25% test split yielded accuracy 0.785, precision 0.396, recall 0.644, F1 0.490, ROC-AUC 0.817, and PR-AUC 0.568. Out-of-fold employee scores support exploratory ranking, while SHAP provides local model explanations when compatible. The CSV is an IBM HR Analytics sample and is not actual Palo Alto Networks employee data. Outputs are not calibrated forecasts or employment decisions.

## Introduction and problem statement

Attrition can affect workforce continuity. Predictive models may summarize historical patterns, but they cannot establish why a person leaves or what would change an outcome. This project evaluates whether standard classification methods can distinguish attrition labels in the supplied sample while exposing error tradeoffs and limitations.

## Objectives

Validate and explore the CSV; engineer descriptive features; compare class-aware classifiers without test-set model selection; provide exploratory employee scores and explanations; and deliver a usable Streamlit dashboard with reproducible outputs.

## Dataset description

The CSV contains 1,470 records and 31 columns with a binary `Attrition` outcome. There are 1,233 records labeled no attrition and 237 labeled attrition (16.1%). The validation run found no missing cells or duplicate rows. The data is the IBM HR Analytics sample, despite its local filename; it does not identify actual employees of Palo Alto Networks. Variables cover role, travel, compensation, satisfaction, workload, and tenure.

## Methodology and preprocessing

A fixed seed (42) produced a stratified 75/25 training/test split. Candidate selection used five-fold stratified CV solely within the training partition. The final test split was not scored until after selection was fixed. Selection score is the mean of the CV mean F1, attrition recall, ROC-AUC, and PR-AUC. Metrics use a 0.50 probability cutoff for class labels; AUC metrics use continuous probabilities. Numeric inputs are median-imputed and standardized; categorical inputs are mode-imputed and one-hot encoded inside each CV/training pipeline. Row identifiers and constant administrative fields are excluded. Logistic Regression and Random Forest use class weighting; no resampling is used.

## Exploratory data analysis

The expanded notebook and generated chart suite show attrition percentages and group denominators for department, role, overtime, business travel, satisfaction, age bands, income quartiles, work-life balance, tenure, current-role tenure, and promotion delay. In this sample, attrition is highest in Sales Representative (39.8%, n=83), overtime Yes (30.5%, n=416), lowest work-life balance group (31.2%, n=80), and age 18–25 (35.8%, n=123). Overall attrition is 16.1%. Rates in smaller groups are uncertain and are descriptive comparisons only.

The notebook uses unadjusted chi-square/Cramér's V summaries for categorical features and Mann–Whitney comparisons for numeric distributions, and explains their limitations. Tests do not control for confounding or multiple comparisons and should not be interpreted as evidence of causes.

## Feature engineering

Derived income per total experience (denominator clipped to one), promotion delay, company tenure ratio, engagement score, overtime indicator, combined overtime/low-balance indicator, and a career-stagnation proxy. These are analytic summaries with unvalidated assumptions, not causal or psychological constructs.

## Model development and evaluation

Logistic Regression, Random Forest, Gradient Boosting, and XGBoost were available and evaluated. Cross-validation selection results and held-out test metrics from the final run are below.

| Model | CV selection score | Test accuracy | Test precision | Test attrition recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (candidate) | 0.676 | 0.785 | 0.396 | 0.644 | 0.490 | 0.817 | 0.568 |
| XGBoost | 0.563 | 0.859 | 0.652 | 0.254 | 0.366 | 0.785 | 0.510 |
| Gradient Boosting | 0.552 | 0.851 | 0.591 | 0.220 | 0.321 | 0.792 | 0.484 |
| Random Forest | 0.499 | 0.842 | 0.524 | 0.186 | 0.275 | 0.801 | 0.458 |

All test metrics are from the same 368-record test split. Model choice was fixed from training CV before these results were computed. The candidate reaches more attrition cases at the default cutoff, with lower precision and accuracy than the ensembles. Accuracy alone would conceal missed attrition cases in this imbalanced target.

## Risk scoring and explainability

Employee scores are five-fold out-of-fold predictions: a row is excluded from the fold estimator generating its score. They remain exploratory and non-independent because candidate selection uses overlapping training rows, and the dataset is small. They are not calibrated future probabilities. Risk category boundaries are Low below 30%, Medium from 30% through 60% inclusive, and High above 60%. The dashboard implements SHAP individual waterfall views on transformed model features when the installed SHAP version is compatible. Its fallback is one-feature replacement sensitivity and is explicitly not called SHAP. Global permutation importance is separate from local explanation. Neither establishes causality.

## Recommendations

Use only aggregate results to inform voluntary listening and supportive retention research. Validate any potential intervention prospectively, assess calibration and subgroup errors, and preserve human oversight. Individual scores should not drive hiring, compensation, promotion, scheduling, or termination decisions.

## Ethical considerations and limitations

This sample is not representative evidence for a present employer. It may encode historical patterns or bias. The project has no external validation, calibration study, fairness audit, or causal design. Statistical comparisons are unadjusted, and small group rates can vary substantially. Model probabilities can be wrong and scores should not be treated as individual facts. Privacy, consent, governance, and legal review are required before any real-world workforce analysis.

## Conclusion

Training-fold cross-validation selected Logistic Regression under the prespecified balanced criterion; the untouched test evaluation confirms a recall/F1 tradeoff versus higher-accuracy comparison models. The project demonstrates a transparent exploratory workflow, not an operational employee prediction system. Representative data, calibration, fairness assessment, governance, and prospective evaluation would be required before any deployment consideration.

## References

1. IBM, *IBM HR Analytics Employee Attrition & Performance* sample dataset. Provenance stated from supplied dataset context; the CSV itself was inspected directly.
2. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. Saito & Rehmsmeier (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3).
