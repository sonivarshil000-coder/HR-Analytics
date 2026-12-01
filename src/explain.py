"""Local explanation helpers; neither SHAP nor perturbation is causal evidence."""
import numpy as np
import pandas as pd
from .pipeline import engineer

def explain_employee(bundle, raw_df, row_index):
    feature_columns=bundle['feature_columns']; row=engineer(raw_df.iloc[[row_index]].drop(columns=['Attrition'],errors='ignore'))[feature_columns]
    try:
        import shap
        background_raw=raw_df.drop(columns=['Attrition'],errors='ignore').sample(min(24,len(raw_df)),random_state=42)
        background=engineer(background_raw)[feature_columns]
        prep=bundle['model'].named_steps['prep']; estimator=bundle['model'].named_steps['model']
        background_t=prep.transform(background); row_t=prep.transform(row)
        if hasattr(background_t,'toarray'): background_t=background_t.toarray()
        if hasattr(row_t,'toarray'): row_t=row_t.toarray()
        transformed_names=prep.get_feature_names_out()
        explainer=shap.Explainer(estimator,background_t,feature_names=transformed_names)
        values=explainer(row_t)
        explanation=values[0]
        # For binary classifiers some SHAP versions return [features, classes]. Show positive-class contribution.
        if np.asarray(explanation.values).ndim==2:
            explanation=shap.Explanation(values=explanation.values[:,1],base_values=explanation.base_values[1],
                data=explanation.data,feature_names=transformed_names)
        return {'kind':'shap','explanation':explanation,'shap':shap,'probability':float(bundle['model'].predict_proba(row)[:,1][0]),'message':'SHAP local contributions from the selected model relative to its sampled background; contributions describe the model output and are not causes.'}
    except Exception as exc:
        # Honest local fallback: single-feature replacement sensitivity, not a SHAP decomposition.
        center=raw_df.drop(columns=['Attrition'],errors='ignore')
        base=raw_df.iloc[[row_index]].drop(columns=['Attrition'],errors='ignore').copy()
        base_prob=float(bundle['model'].predict_proba(row)[:,1][0]); effects=[]
        for col in base.columns:
            alt=base.copy()
            if pd.api.types.is_numeric_dtype(center[col]): alt[col]=center[col].median()
            else: alt[col]=center[col].mode(dropna=True).iloc[0]
            altx=engineer(alt)[feature_columns]
            effects.append({'feature':col,'change_vs_reference':float(bundle['model'].predict_proba(altx)[:,1][0]-base_prob)})
        effects=pd.DataFrame(effects).sort_values('change_vs_reference',key=abs,ascending=False)
        return {'kind':'perturbation','effects':effects,'probability':base_prob,
            'message':f'SHAP was unavailable or incompatible ({type(exc).__name__}: {exc}). Showing one-feature replacement sensitivity vs sample median/mode; this is not SHAP and is not causal.'}
