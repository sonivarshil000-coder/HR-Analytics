# Machine Learning Based Employee Attrition Prediction and Risk Scoring

This existing project analyzes the **IBM HR Analytics sample dataset** supplied as `Palo Alto Networks.csv`. The filename is not provenance: these records are not actual Palo Alto Networks employees. This is exploratory analytics, not a system for automated or adverse employment decisions.

## Run

```powershell
python -m pip install -r requirements.txt
python -m src.pipeline
python -m src.eda
python -m streamlit run dashboard/app.py
```

The model-selection protocol reserves a stratified 25% test split. Candidate models are compared with five-fold stratified CV on the remaining training data. Selection uses the mean of CV F1, attrition recall, ROC-AUC, and PR-AUC. Only after that candidate is fixed are all candidates evaluated on the test split; test results do not affect selection. Preprocessing is fitted inside each fold pipeline. Class weights address imbalance for Logistic Regression and Random Forest. The selected model is refitted on all rows for hypothetical dashboard scoring.

## Final run

The CSV has 1,470 rows and 31 columns, no missing cells or exact duplicate rows, and 237 attrition records (16.1%). Five-fold training CV selected Logistic Regression (selection score 0.676). On the held-out test set (368 rows), it achieved accuracy 0.785, precision 0.396, attrition recall 0.644, F1 0.490, ROC-AUC 0.817, and PR-AUC 0.568. The model comparison page reports every candidate's CV summary and separate test metrics. Full precision values are in `reports/model_metrics.csv`.

## Employee scoring and explanations

`reports/employee_risk_scores.csv` contains out-of-fold estimates: each row's probability comes from a fold model that excluded that row. They remain exploratory and non-independent because the model family was selected using overlapping training data; they are not calibrated prospective individual forecasts. Default bands are Low <30%, Medium 30% through 60% inclusive, High >60%. Dashboard controls preserve `low < high`. The employee report uses synthetic sample row IDs and only contains department, role, probability, score, category, and scoring-basis fields.

The Explainability page uses SHAP to produce a local waterfall for the selected full-data model when compatible. If SHAP fails or is absent, it shows one-feature replacement sensitivity, clearly labeled as a fallback and not as SHAP. Both describe model behavior, not causes.

## Structure

`src/` contains modeling, EDA, and explainability; `notebooks/employee_attrition_eda.ipynb` has group-rate charts and exploratory statistical comparisons; `dashboard/` contains the Streamlit app; `models/` stores the refitted model; `reports/` stores evaluation, OOF scores, paper, and executive summary; `assets/` stores rate charts and correlations. The CSV remains at project root for backward compatibility.

## Limitations

The sample may be dated and is not representative of any named employer. Probabilities are not calibrated; model selection and OOF reporting use the same sample; no external validation or fairness audit is included. EDA tests are unadjusted, descriptive comparisons and do not address confounding, multiple testing, or causation. Do not use individual scores to make hiring, pay, promotion, or termination decisions.
