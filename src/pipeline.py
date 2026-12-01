from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'Palo Alto Networks.csv'; MODELS=ROOT/'models'; REPORTS=ROOT/'reports'; ASSETS=ROOT/'assets'
TARGET='Attrition'; ID_COL='EmployeeNumber'; DROP_COLS=['EmployeeCount','Over18','StandardHours']
SCORING={'accuracy':'accuracy','precision':'precision','recall':'recall','f1':'f1','roc_auc':'roc_auc','pr_auc':'average_precision'}

def load_data(): return pd.read_csv(DATA)

def validate(df):
    return {'rows':int(len(df)),'columns':int(len(df.columns)),'missing_cells':int(df.isna().sum().sum()),
        'duplicate_rows':int(df.duplicated().sum()),'target_counts':{str(k):int(v) for k,v in df[TARGET].value_counts().items()},
        'dtypes':{k:str(v) for k,v in df.dtypes.items()}}

def engineer(df):
    x=df.copy()
    if TARGET in x: x=x.drop(columns=[TARGET])
    x=x.drop(columns=[c for c in DROP_COLS+[ID_COL] if c in x],errors='ignore')
    x['IncomePerExperience']=x['MonthlyIncome']/x['TotalWorkingYears'].clip(lower=1)
    x['PromotionDelay']=((x['YearsSinceLastPromotion']>=5)&(x['YearsAtCompany']>=5)).astype(int)
    x['TenureRatio']=x['YearsAtCompany']/x['TotalWorkingYears'].clip(lower=1)
    x['EngagementScore']=x[['JobSatisfaction','EnvironmentSatisfaction','JobInvolvement','WorkLifeBalance']].mean(axis=1)
    x['OvertimeIndicator']=(x['OverTime']=='Yes').astype(int)
    x['WorkloadStressIndicator']=((x['OverTime']=='Yes')&(x['WorkLifeBalance']<=2)).astype(int)
    x['CareerStagnationIndicator']=((x['YearsAtCompany']>=5)&(x['YearsInCurrentRole']>=4)&(x['YearsSinceLastPromotion']>=3)).astype(int)
    return x

def risk_categories(probabilities, low=.30, high=.60):
    if not (0 <= low < high <= 1): raise ValueError('Risk boundaries must satisfy 0 <= low < high <= 1.')
    p=np.asarray(probabilities,dtype=float)
    return np.select([p < low,p <= high],['Low Risk','Medium Risk'],default='High Risk')

def build_pipeline(X, model):
    cat=X.select_dtypes(include=['object','category']).columns.tolist(); num=[c for c in X.columns if c not in cat]
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
        ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    return Pipeline([('prep',prep),('model',model)])

def candidates():
    result={'Logistic Regression':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42),
      'Random Forest':RandomForestClassifier(n_estimators=350,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1),
      'Gradient Boosting':GradientBoostingClassifier(random_state=42)}
    try:
        from xgboost import XGBClassifier
        result['XGBoost']=XGBClassifier(n_estimators=300,max_depth=3,learning_rate=.04,subsample=.85,colsample_bytree=.85,
            eval_metric='logloss',random_state=42,n_jobs=1)
    except Exception: pass
    return result

def _test_metrics(y, prob):
    pred=(prob>=.5).astype(int)
    return {'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),
        'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),
        'roc_auc':roc_auc_score(y,prob),'pr_auc':average_precision_score(y,prob)}

def train():
    for p in [MODELS,REPORTS,ASSETS]: p.mkdir(exist_ok=True)
    df=load_data(); audit=validate(df); audit['feature_engineered_count']=len(engineer(df).columns)
    y=df[TARGET].astype(int); X=engineer(df)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42); rows=[]; fitted={}
    # Candidate selection uses training folds only. The final test split is not scored until after selection.
    for name,est in candidates().items():
        pipe=build_pipeline(X,est)
        result=cross_validate(pipe,Xtr,ytr,cv=cv,scoring=SCORING,n_jobs=1,return_train_score=False)
        row={'model':name}
        for metric in SCORING:
            vals=result['test_'+metric]; row['cv_'+metric]=float(np.mean(vals)); row['cv_'+metric+'_std']=float(np.std(vals,ddof=1))
        row['cv_selection_score']=float(np.mean([row['cv_f1'],row['cv_recall'],row['cv_roc_auc'],row['cv_pr_auc']]))
        pipe.fit(Xtr,ytr); fitted[name]=pipe; rows.append(row)
    cv_table=pd.DataFrame(rows); winner=cv_table.sort_values(['cv_selection_score','cv_recall'],ascending=False).iloc[0]['model']
    # Final test evaluation is performed only after the CV-based choice is fixed.
    metric_rows=[]; all_test_probs={}
    for name,pipe in fitted.items():
        prob=pipe.predict_proba(Xte)[:,1]; all_test_probs[name]=prob
        cvrow=cv_table.loc[cv_table.model==name].iloc[0].to_dict()
        metric_rows.append({**cvrow,**_test_metrics(yte,prob)})
        pred=(prob>=.5).astype(int)
        pd.DataFrame(confusion_matrix(yte,pred),index=['Actual 0','Actual 1'],columns=['Predicted 0','Predicted 1']).to_csv(REPORTS/f'confusion_matrix_{_slug(name)}.csv')
        pd.DataFrame({'actual':yte.to_numpy(),'probability':prob,'prediction':pred}).to_csv(REPORTS/f'test_predictions_{_slug(name)}.csv',index=False)
        (REPORTS/f'classification_report_{_slug(name)}.txt').write_text(classification_report(yte,pred,zero_division=0))
        fpr,tpr,_=roc_curve(yte,prob); precision,recall,_=precision_recall_curve(yte,prob)
        pd.DataFrame({'fpr':fpr,'tpr':tpr}).to_csv(REPORTS/f'roc_curve_{_slug(name)}.csv',index=False)
        pd.DataFrame({'precision':precision,'recall':recall}).to_csv(REPORTS/f'pr_curve_{_slug(name)}.csv',index=False)
    score_df=pd.DataFrame(metric_rows).sort_values('cv_selection_score',ascending=False)
    score_df['candidate_status']=np.where(score_df.model==winner,'Production candidate','Comparison model')
    score_df.to_csv(REPORTS/'model_metrics.csv',index=False)
    # Keep the original generic report paths as mirrors of the selected candidate for compatibility.
    selected_prob=all_test_probs[winner]; selected_pred=(selected_prob>=.5).astype(int); slug=_slug(winner)
    pd.DataFrame({'actual':yte.to_numpy(),'probability':selected_prob,'prediction':selected_pred}).to_csv(REPORTS/'test_predictions.csv',index=False)
    pd.read_csv(REPORTS/f'confusion_matrix_{slug}.csv',index_col=0).to_csv(REPORTS/'confusion_matrix.csv')
    pd.read_csv(REPORTS/f'roc_curve_{slug}.csv').to_csv(REPORTS/'roc_curve.csv',index=False)
    pd.read_csv(REPORTS/f'pr_curve_{slug}.csv').to_csv(REPORTS/'pr_curve.csv',index=False)
    (REPORTS/'classification_report.txt').write_text((REPORTS/f'classification_report_{slug}.txt').read_text())
    # OOF probabilities give each sample row an estimate from a model that did not train on that row.
    selected_est=candidates()[winner]; selected_cv=build_pipeline(X,selected_est)
    oof=cross_val_predict(selected_cv,X,y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
    risk=df[['Department','JobRole']].copy(); risk.insert(0,'EmployeeID',[f'EMP-{i:04d}' for i in range(1,len(df)+1)])
    risk['AttritionProbability']=oof; risk['RiskScore']=(100*oof).round(1); risk['RiskCategory']=risk_categories(oof)
    risk['ScoringBasis']='Out-of-fold exploratory estimate'; risk.to_csv(REPORTS/'employee_risk_scores.csv',index=False)
    # Refit selected candidate on all available data for dashboard scenarios and future scoring.
    production=build_pipeline(X,selected_est); production.fit(X,y)
    joblib.dump({'model':production,'feature_columns':list(X.columns),'model_name':winner,'threshold':.5,
        'risk_scoring_basis':'out-of-fold exploratory estimate','cv_selection_score':float(score_df.loc[score_df.model==winner,'cv_selection_score'].iloc[0])},MODELS/'attrition_model.joblib')
    (REPORTS/'audit.json').write_text(json.dumps(audit,indent=2))
    (REPORTS/'selection.json').write_text(json.dumps({'selected_model':winner,'selection_method':'mean of 5-fold training CV F1, recall, ROC-AUC, PR-AUC','test_set_used_for_selection':False},indent=2))
    # Importance is measured using the untouched holdout, on the model fit to the training split.
    perm=permutation_importance(fitted[winner],Xte,yte,n_repeats=8,random_state=42,scoring='average_precision',n_jobs=1)
    pd.DataFrame({'feature':X.columns,'importance':perm.importances_mean,'std':perm.importances_std}).sort_values('importance',ascending=False).to_csv(REPORTS/'feature_importance.csv',index=False)
    return score_df,winner,audit

def _slug(name): return name.lower().replace(' ','_')

if __name__=='__main__':
    s,w,a=train(); print(s[['model','cv_selection_score','accuracy','precision','recall','f1','roc_auc','pr_auc']].to_string(index=False)); print('Selected by training CV:',w); print('Audit:',a)
