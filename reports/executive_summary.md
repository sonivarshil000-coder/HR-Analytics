# Executive Summary

## Project overview

The project analyzes attrition patterns using the supplied IBM HR Analytics sample and provides model comparison, out-of-fold exploratory scores, local explanations, and a Streamlit dashboard. The CSV does not represent actual Palo Alto Networks employees.

## Dataset and observed findings

The dataset contains 1,470 rows, 31 columns, no missing cells or duplicate rows, and 237 attrition labels (16.1%). Descriptive sample rates were higher for Sales Representatives (39.8%, n=83), records marked overtime (30.5%, n=416), and the lowest work-life-balance group (31.2%, n=80). Small groups and confounding limit interpretation; these rates are not causal findings.

## Model results

Five-fold stratified CV on the training split selected class-weighted Logistic Regression using the mean of F1, attrition recall, ROC-AUC, and PR-AUC. The untouched 25% test set measured accuracy 78.5%, precision 39.6%, attrition recall 64.4%, F1 49.0%, ROC-AUC 81.7%, and PR-AUC 56.8%. XGBoost comparison results were accuracy 85.9%, precision 65.2%, recall 25.4%, F1 36.6%, ROC-AUC 78.5%, PR-AUC 51.0%. Higher accuracy came with lower attrition recall in the comparison models.

## Risk scores and recommendations

Employee table probabilities are out-of-fold exploratory estimates, not calibrated independent forecasts. SHAP local waterfall explanations run in this environment; fallback sensitivity analysis is labeled separately. Use aggregate analysis to inform supportive, voluntary retention research, not individual adverse decisions.

## Limitations and ethics

This sample may be old and does not represent a present workforce. OOF scores are still non-independent because candidate selection uses overlapping training rows. No calibration, fairness, external, or prospective validation was performed. Statistical tests are unadjusted and descriptive. Do not use model scores for automated hiring, pay, promotion, scheduling, or termination decisions.
