from pathlib import Path
import sys
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.pipeline import engineer, risk_categories
from src.explain import explain_employee
REPORTS=ROOT/'reports'
st.set_page_config(page_title='People Analytics | Attrition Insights',page_icon='P',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--ink:#14243a;--muted:#64748b;--line:#e5eaf1;--surface:#fff;--canvas:#f5f7fb;--blue:#315fbd;--teal:#0c8b83}
.stApp{background:var(--canvas);color:var(--ink);font-family:'DM Sans',sans-serif}
.block-container{padding-top:1.4rem;padding-bottom:2rem;max-width:1500px}
h1,h2,h3{font-family:'Manrope',sans-serif;color:var(--ink);letter-spacing:-.025em}
[data-testid="stSidebar"]{background:#10243a;border-right:0}
[data-testid="stSidebar"] *{color:#eef4ff}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:7px 9px;border-radius:8px}
[data-testid="stMetric"]{background:white;border:1px solid var(--line);border-radius:14px;padding:16px 18px;box-shadow:0 3px 12px #1834520a}
[data-testid="stMetricLabel"]{color:#64748b;font-size:.82rem}
[data-testid="stMetricValue"]{font-family:'Manrope',sans-serif;color:#14243a;font-size:1.75rem}
div[data-testid="stAlert"]{border-radius:12px}
</style>''',unsafe_allow_html=True)

@st.cache_data
def load_data(): return pd.read_csv(ROOT/'Palo Alto Networks.csv'),pd.read_csv(REPORTS/'employee_risk_scores.csv')
@st.cache_resource
def load_bundle(): return joblib.load(ROOT/'models'/'attrition_model.joblib')
df,risks=load_data(); bundle=load_bundle(); metrics=pd.read_csv(REPORTS/'model_metrics.csv')

st.sidebar.markdown('## PEOPLE ANALYTICS')
st.sidebar.caption('Attrition insights · sample data')
nav=st.sidebar.radio('Workspace',['Overview','Employee Risk Explorer','Department Analytics','Model Performance','Explainability','What-if Analysis','Employee Risk Table'],label_visibility='collapsed')
st.sidebar.divider(); st.sidebar.markdown('#### Risk bands')
low=st.sidebar.number_input('Low risk below (%)',min_value=0,max_value=99,value=30,step=1)
high=st.sidebar.number_input('High risk above (%)',min_value=int(low)+1,max_value=100,value=max(60,int(low)+1),step=1)
risks=risks.copy(); risks['RiskCategory']=risk_categories(risks.AttritionProbability,low/100,high/100)
st.sidebar.caption('Low < boundary · Medium includes both boundaries · High > boundary')

st.title(nav)
st.caption('Exploratory decision support · IBM HR Analytics sample · Not employer-specific workforce data')
st.info('This is the IBM HR Analytics sample, not actual Palo Alto Networks employee data. Model scores are exploratory, non-independent estimates and must not be used for automated or adverse employment decisions.')

def employee_index(employee_id): return int(str(employee_id).split('-')[1])-1
def probability(model,row):
    x=engineer(row.drop(columns=['Attrition'],errors='ignore'))[bundle['feature_columns']]
    return float(model.predict_proba(x)[:,1][0])
def selected_id(label='Synthetic sample row'):
    return st.selectbox(label,risks.EmployeeID,key=label)
def global_importance(limit=12):
    fi=pd.read_csv(REPORTS/'feature_importance.csv').head(limit).sort_values('importance')
    return px.bar(fi,x='importance',y='feature',orientation='h',title='Global permutation importance · test-set average precision',color_discrete_sequence=['#315fbd'])

if nav=='Overview':
    a,b,c,d,e=st.columns(5)
    vals=[('Employees',f'{len(df):,}'),('Observed attrition',f'{int(df.Attrition.sum()):,}'),('Observed rate',f'{df.Attrition.mean():.1%}'),('Mean OOF risk score',f'{risks.RiskScore.mean():.1f}'),('High-risk sample rows',f'{(risks.RiskCategory=="High Risk").sum():,}')]
    for col,(label,value) in zip([a,b,c,d,e],vals): col.metric(label,value)
    left,right=st.columns([1,1.3],gap='large')
    with left:
        counts=df.Attrition.map({0:'No attrition',1:'Attrition'}).value_counts().rename_axis('Outcome').reset_index(name='Employees')
        st.plotly_chart(px.pie(counts,names='Outcome',values='Employees',hole=.68,title='Observed attrition distribution',color='Outcome',color_discrete_map={'No attrition':'#d9e2f0','Attrition':'#e4775c'}),width='stretch')
    with right:
        dept=df.groupby('Department',as_index=False).agg(AttritionRate=('Attrition','mean'),Employees=('Attrition','size'))
        dept['AttritionRatePct']=dept.AttritionRate*100
        st.plotly_chart(px.bar(dept,x='Department',y='AttritionRatePct',hover_data=['Employees'],title='Observed attrition rate by department',labels={'AttritionRatePct':'Attrition rate (%)'},color='Department',color_discrete_sequence=['#315fbd','#0c8b83','#7d8ba5']),width='stretch')
    st.caption(f"Production candidate: **{bundle['model_name']}** · selected by five-fold CV on the training split. Employee risk table uses out-of-fold probabilities.")

elif nav=='Employee Risk Explorer':
    rid=selected_id(); i=employee_index(rid); p=risks.iloc[i]
    a,b,c=st.columns(3); a.metric('Out-of-fold probability',f'{p.AttritionProbability:.1%}'); b.metric('Risk score',f'{p.RiskScore:.1f} / 100'); c.metric('Risk category',p.RiskCategory)
    st.caption('Out-of-fold means the row was excluded from the fold model that generated this exploratory estimate. It is not a calibrated individual forecast.')
    left,right=st.columns([1,1.2],gap='large')
    with left:
        st.subheader('Sample profile'); st.json(df.iloc[i].drop('Attrition').to_dict())
    with right:
        st.subheader('Global model context'); st.plotly_chart(global_importance(10),width='stretch')

elif nav=='Department Analytics':
    f1,f2=st.columns(2)
    with f1: deps=st.multiselect('Department',sorted(df.Department.unique()),default=sorted(df.Department.unique()))
    with f2: roles=st.multiselect('Job role',sorted(df.JobRole.unique()),default=sorted(df.JobRole.unique()))
    sub=df[df.Department.isin(deps)&df.JobRole.isin(roles)].copy()
    if sub.empty: st.warning('No rows match these filters.')
    else:
        sub['Attrition label']=sub.Attrition.map({0:'No attrition',1:'Attrition'})
        dep=sub.groupby('Department',as_index=False).agg(AttritionRate=('Attrition','mean'),Employees=('Attrition','size')); dep['Rate (%)']=dep.AttritionRate*100
        role=sub.groupby('JobRole',as_index=False).agg(AttritionRate=('Attrition','mean'),Employees=('Attrition','size')); role['Rate (%)']=role.AttritionRate*100
        a,b=st.columns(2,gap='large')
        a.plotly_chart(px.bar(dep,x='Department',y='Rate (%)',hover_data=['Employees'],title='Observed attrition by department',color='Department',color_discrete_sequence=['#315fbd','#0c8b83','#8796ad']),width='stretch')
        b.plotly_chart(px.bar(role.sort_values('Rate (%)'),x='Rate (%)',y='JobRole',orientation='h',hover_data=['Employees'],title='Observed attrition by role',color_discrete_sequence=['#0c8b83']),width='stretch')
        score_subset=risks[risks.Department.isin(deps)&risks.JobRole.isin(roles)]
        st.plotly_chart(px.box(score_subset,x='Department',y='AttritionProbability',color='Department',title='Distribution of out-of-fold exploratory scores by department'),width='stretch')

elif nav=='Model Performance':
    st.caption('The production candidate is selected only from training-fold cross-validation. All models below are then evaluated on the same untouched stratified test split.')
    chosen=st.selectbox('Inspect model',metrics.model.tolist(),index=metrics.model.tolist().index(bundle['model_name']))
    row=metrics.loc[metrics.model==chosen].iloc[0]
    status='PRODUCTION CANDIDATE' if chosen==bundle['model_name'] else 'COMPARISON MODEL'
    st.markdown(f'**{status}** · **{chosen}**')
    cols=st.columns(6)
    for col,key,title in zip(cols,['accuracy','precision','recall','f1','roc_auc','pr_auc'],['Accuracy','Precision','Attrition recall','F1','ROC-AUC','PR-AUC']): col.metric(title,f'{row[key]:.3f}')
    with st.expander('Training cross-validation selection details'):
        st.write('Selection score is the mean of fold-average F1, attrition recall, ROC-AUC, and PR-AUC. Test metrics did not select the candidate.')
        st.dataframe(metrics[['model','candidate_status','cv_selection_score','cv_f1','cv_recall','cv_roc_auc','cv_pr_auc']],hide_index=True,width='stretch')
    slug=chosen.lower().replace(' ','_')
    cm=pd.read_csv(REPORTS/f'confusion_matrix_{slug}.csv',index_col=0)
    left,right=st.columns([.85,1.15],gap='large')
    left.plotly_chart(px.imshow(cm,text_auto=True,color_continuous_scale='Blues',title=f'{chosen} · held-out confusion matrix'),width='stretch')
    roc=pd.read_csv(REPORTS/f'roc_curve_{slug}.csv'); pr=pd.read_csv(REPORTS/f'pr_curve_{slug}.csv')
    a,b=right.columns(2)
    a.plotly_chart(go.Figure(go.Scatter(x=roc.fpr,y=roc.tpr,mode='lines',line={'color':'#315fbd','width':3},name=chosen)).update_layout(title='ROC curve',xaxis_title='False positive rate',yaxis_title='True positive rate',height=330),width='stretch')
    b.plotly_chart(go.Figure(go.Scatter(x=pr.recall,y=pr.precision,mode='lines',line={'color':'#0c8b83','width':3},name=chosen)).update_layout(title='Precision-recall curve',xaxis_title='Recall',yaxis_title='Precision',height=330),width='stretch')
    st.code((REPORTS/f'classification_report_{slug}.txt').read_text())
    st.plotly_chart(px.bar(metrics.sort_values('cv_selection_score',ascending=False),x='model',y='cv_selection_score',color='candidate_status',title='Training CV model selection score',color_discrete_map={'Production candidate':'#0c8b83','Comparison model':'#91a0b7'}),width='stretch')

elif nav=='Explainability':
    rid=selected_id('Employee for local explanation'); i=employee_index(rid)
    left,right=st.columns([1,1.2],gap='large')
    with left:
        st.metric('Out-of-fold exploratory probability',f"{risks.iloc[i].AttritionProbability:.1%}")
        st.plotly_chart(global_importance(15),width='stretch')
        st.caption('Global permutation importance ranks test-set feature associations; it does not explain this employee or establish causes.')
    with right:
        st.subheader('Individual feature contribution')
        st.caption('Local SHAP values explain the full-data refit shown in the what-if simulator. They do not decompose the employee table’s out-of-fold estimate.')
        with st.spinner('Calculating local explanation…'):
            explanation=explain_employee(bundle,df,i)
        st.caption(explanation['message'])
        if explanation['kind']=='shap':
            shap=explanation['shap']; ax=shap.plots.waterfall(explanation['explanation'],max_display=12,show=False)
            st.pyplot(ax.figure,clear_figure=True)
        else:
            effects=explanation['effects'].head(12).sort_values('change_vs_reference')
            st.plotly_chart(px.bar(effects,x='change_vs_reference',y='feature',orientation='h',title='One-feature replacement sensitivity (not SHAP)',labels={'change_vs_reference':'Probability change vs reference'},color_discrete_sequence=['#315fbd']),width='stretch')

elif nav=='What-if Analysis':
    st.warning('Hypothetical scenario only. These model outputs are not causal estimates, guaranteed outcomes, or decision recommendations.')
    rid=selected_id('Sample employee to simulate'); i=employee_index(rid); baseline=df.iloc[[i]].drop(columns=['Attrition']).copy(); changed=baseline.copy()
    with st.form('scenario_form'):
        c1,c2,c3=st.columns(3)
        changed.loc[:, 'Age']=c1.number_input('Age',18,100,int(baseline.Age.iloc[0]))
        changed.loc[:, 'MonthlyIncome']=c2.number_input('Monthly income',0,1000000,int(baseline.MonthlyIncome.iloc[0]),step=100)
        changed.loc[:, 'OverTime']=c3.selectbox('Overtime',['No','Yes'],index=['No','Yes'].index(str(baseline.OverTime.iloc[0])))
        c1,c2,c3=st.columns(3)
        changed.loc[:, 'JobSatisfaction']=c1.slider('Job satisfaction',1,4,int(baseline.JobSatisfaction.iloc[0]))
        changed.loc[:, 'EnvironmentSatisfaction']=c2.slider('Environment satisfaction',1,4,int(baseline.EnvironmentSatisfaction.iloc[0]))
        changed.loc[:, 'WorkLifeBalance']=c3.slider('Work-life balance',1,4,int(baseline.WorkLifeBalance.iloc[0]))
        c1,c2,c3=st.columns(3); total=int(baseline.TotalWorkingYears.iloc[0]); tenure=int(baseline.YearsAtCompany.iloc[0])
        years=c1.number_input('Years at company',0,max(0,total),min(tenure,max(0,total)))
        role_years=c2.number_input('Years in current role',0,int(years),min(int(baseline.YearsInCurrentRole.iloc[0]),int(years)))
        promo_years=c3.number_input('Years since last promotion',0,int(years),min(int(baseline.YearsSinceLastPromotion.iloc[0]),int(years)))
        changed.loc[:,'YearsAtCompany']=years; changed.loc[:,'YearsInCurrentRole']=role_years; changed.loc[:,'YearsSinceLastPromotion']=promo_years
        submitted=st.form_submit_button('Recalculate scenario',type='primary')
    scenario_working_years=min(int(baseline.TotalWorkingYears.iloc[0]),max(0,int(changed.Age.iloc[0])-18))
    changed.loc[:,'TotalWorkingYears']=scenario_working_years
    changed.loc[:,'YearsAtCompany']=min(int(changed.YearsAtCompany.iloc[0]),scenario_working_years)
    changed.loc[:,'YearsInCurrentRole']=min(int(changed.YearsInCurrentRole.iloc[0]),int(changed.YearsAtCompany.iloc[0]))
    changed.loc[:,'YearsSinceLastPromotion']=min(int(changed.YearsSinceLastPromotion.iloc[0]),int(changed.YearsAtCompany.iloc[0]))
    changed.loc[:,'YearsWithCurrManager']=min(int(baseline.YearsWithCurrManager.iloc[0]),int(changed.YearsInCurrentRole.iloc[0]))
    st.caption('Validation constrains total experience to age minus 18, company tenure to total experience, and role, manager, and promotion tenure to company/role tenure. Derived features are recalculated. The what-if baseline is the refitted model score, not the OOF table score.')
    original=probability(bundle['model'],baseline); scenario=probability(bundle['model'],changed); delta=scenario-original
    a,b,c=st.columns(3); a.metric('Original probability',f'{original:.1%}'); b.metric('Scenario probability',f'{scenario:.1%}'); c.metric('Probability difference',f'{delta:+.1%}')
    st.caption('Scenario results reflect model sensitivity under modified inputs. They do not estimate the causal effect of changing a workplace condition.')

elif nav=='Employee Risk Table':
    a,b,c=st.columns([1,1,1.2])
    with a: deps=st.multiselect('Department',sorted(risks.Department.unique()),default=sorted(risks.Department.unique()))
    with b: roles=st.multiselect('Job role',sorted(risks.JobRole.unique()),default=sorted(risks.JobRole.unique()))
    with c: minimum=st.slider('Minimum exploratory probability (%)',0,100,0)
    sub=risks[risks.Department.isin(deps)&risks.JobRole.isin(roles)&(risks.AttritionProbability>=minimum/100)]
    st.caption('Rows use out-of-fold estimates. Scores are non-independent exploratory rankings, not calibrated individual forecasts.')
    st.dataframe(sub[['EmployeeID','Department','JobRole','AttritionProbability','RiskScore','RiskCategory','ScoringBasis']].sort_values('AttritionProbability',ascending=False),hide_index=True,width='stretch')
