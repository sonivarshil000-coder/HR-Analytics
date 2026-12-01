"""Generate labeled attrition rate charts with denominators and an explicit descriptive caveat."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'Palo Alto Networks.csv'; OUT=ROOT/'assets'

def rate_chart(df,column,filename,title=None):
    grouped=df.groupby(column,observed=True).Attrition.agg(['mean','size']).reset_index().sort_values('mean')
    grouped['rate_pct']=grouped['mean']*100
    fig,ax=plt.subplots(figsize=(max(7,min(12,1+len(grouped)*.65)),4.6))
    bars=ax.bar(grouped[column].astype(str),grouped.rate_pct,color='#315fbd')
    ax.axhline(df.Attrition.mean()*100,color='#e4775c',linestyle='--',label=f"Overall sample rate {df.Attrition.mean():.1%}")
    ax.set(title=title or f'Observed attrition rate by {column}',ylabel='Attrition rate (%)',xlabel=column)
    ax.tick_params(axis='x',rotation=35); ax.set_ylim(0,max(35,grouped.rate_pct.max()*1.24)); ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False)
    for bar,n,pct in zip(bars,grouped['size'],grouped.rate_pct): ax.annotate(f'{pct:.1f}%\nn={n}',(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
    fig.text(.01,.01,'Descriptive sample association only; group differences are not causal.',fontsize=8,color='#64748b')
    fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(OUT/filename,dpi=150); plt.close(fig)
    high=grouped.iloc[-1]; low=grouped.iloc[0]
    print(f"{column}: highest {high[column]} {high.rate_pct:.1f}% (n={high['size']}), lowest {low[column]} {low.rate_pct:.1f}% (n={low['size']})")

def generate():
    OUT.mkdir(exist_ok=True); df=pd.read_csv(DATA)
    cols=['Department','JobRole','OverTime','BusinessTravel','JobSatisfaction','EnvironmentSatisfaction','WorkLifeBalance']
    for c in cols: rate_chart(df,c,f'attrition_rate_{c.lower()}.png')
    group_specs=[('Age','AgeBand',[17,25,35,45,55,100],['18–25','26–35','36–45','46–55','56+']),
        ('MonthlyIncome','IncomeBand',None,None),('YearsAtCompany','CompanyTenureBand',[-1,1,3,5,10,40],['0–1','2–3','4–5','6–10','11+']),
        ('YearsInCurrentRole','CurrentRoleTenureBand',[-1,1,3,5,20],['0–1','2–3','4–5','6+']),
        ('YearsSinceLastPromotion','PromotionDelayBand',[-1,0,2,5,20],['0','1–2','3–5','6+'])]
    for c,name,bins,labels in group_specs:
        if bins: df[name]=pd.cut(df[c],bins=bins,labels=labels,include_lowest=True)
        else: df[name]=pd.qcut(df[c],4,duplicates='drop')
        rate_chart(df,name,f'attrition_rate_{name.lower()}.png',f'Observed attrition rate by {name}')
    corr=df.select_dtypes('number').corr()
    fig,ax=plt.subplots(figsize=(12,9)); im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr)),corr.columns,rotation=90); ax.set_yticks(range(len(corr)),corr.columns); ax.set_title('Numeric feature correlation (association only)')
    fig.colorbar(im,ax=ax,label='Pearson correlation'); fig.tight_layout(); fig.savefig(OUT/'correlation.png',dpi=150); plt.close(fig)

if __name__=='__main__': generate()
