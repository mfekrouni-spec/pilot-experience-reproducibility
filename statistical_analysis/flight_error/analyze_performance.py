"""Reproduce the manuscript's exploratory performance context and figures.

Install the recorded scientific dependencies in a separate Python environment.
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, platform, sys

P = argparse.ArgumentParser()
P.add_argument('--input', required=True)
P.add_argument('--out', required=True)
P.add_argument('--scientific-deps', help='Optional path to an existing scientific dependency directory')
P.add_argument('--draws', type=int, default=50000)
P.add_argument('--seed', type=int, default=20261026)
A = P.parse_args()
if A.scientific_deps and Path(A.scientific_deps).is_dir():
    sys.path.insert(0, A.scientific_deps)
import numpy as np
import pandas as pd
import scipy
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from openpyxl import load_workbook

OUT = Path(A.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'figures').mkdir(exist_ok=True)
SOURCE = Path(A.input).resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def number(v, field, row):
    if v is None or (isinstance(v,str) and not v.strip()):
        raise ValueError(f'Missing {field} at worksheet row {row}; no imputation permitted')
    if isinstance(v,str):
        v = v.strip().replace('\u00a0','')
        if ',' in v:
            if '.' in v or v.count(',') != 1:
                raise ValueError(f'Ambiguous numeric locale in {field} at row {row}')
            v = v.replace(',','.')
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f'Nonfinite {field} at row {row}')
    return v

wb=load_workbook(SOURCE,read_only=True,data_only=True)
ws=wb['data']; raw=list(ws.values); headers=list(raw[0])
fields=['Subject','run','level','flight_hours','performance']
cols={k:headers.index(k) for k in fields}
records=[]; text_values=0
for rownum,row in enumerate(raw[1:],start=2):
    if not any(v is not None for v in row):
        continue
    records.append({k:number(row[j],k,rownum) for k,j in cols.items()})
    text_values += isinstance(row[cols['performance']],str)
wb.close()
d=pd.DataFrame(records)
for c in ['Subject','run','level']:
    assert np.equal(d[c],np.floor(d[c])).all(), c
    d[c]=d[c].astype(int)
assert not d.duplicated(['Subject','run']).any(), 'Duplicate trial key'
assert d.groupby('Subject').flight_hours.nunique().eq(1).all(), 'Inconsistent participant hours'
assert d.performance.gt(0).all(), 'Expected positive recorded scores'
assert sorted(d.level.unique().tolist()) == [1,2,3,4], 'Changed condition schema'
d['experienced']=(d.flight_hours>=1000).astype(int)
d['group']=d.experienced.map({0:'Less experienced',1:'Experienced'})
d.sort_values(['Subject','run']).to_csv(OUT/'run_outcomes.csv',index=False)
pc=d.groupby(['Subject','experienced','group','level'],as_index=False).agg(
    mean_score=('performance','mean'), n_runs=('performance','size'),
    median_score=('performance','median'))
pc.to_csv(OUT/'participant_condition_scores.csv',index=False)
wide=pc.pivot(index='Subject',columns='level',values='mean_score').sort_index()
assert wide.notna().all().all(), 'Incomplete participant condition coverage'
meta=d.groupby('Subject').agg(experienced=('experienced','first'),
    flight_hours=('flight_hours','first'),n_runs=('run','size'),
    ordinary_run_mean=('performance','mean'),ordinary_run_median=('performance','median'))
pt=meta.join(wide.rename(columns={i:f'level_{i}' for i in [1,2,3,4]}))
pt['overall']=wide.mean(axis=1)
for k in [2,3,4]:pt[f'change_{k}_minus_1']=wide[k]-wide[1]
pt.to_csv(OUT/'participant_outcomes.csv')
names=['overall','level_1','level_2','level_3','level_4','change_2_minus_1','change_3_minus_1','change_4_minus_1']
labels=['Overall','Level 1','Level 2','Level 3','Level 4','Level 2 minus level 1','Level 3 minus level 1','Level 4 minus level 1']
groups={g:pt.loc[pt.experienced.eq(g),names].to_numpy(float) for g in [0,1]}
rng=np.random.default_rng(A.seed)
boots={}
for g,x in groups.items():
    idx=rng.integers(0,len(x),size=(A.draws,len(x)))
    boots[g]=x[idx].mean(axis=1)
diffboot=boots[1]-boots[0]
desc=[];comp=[]
for j,(name,label) in enumerate(zip(names,labels)):
    for g,x in groups.items():
        vals=x[:,j];ci=np.quantile(boots[g][:,j],[.025,.975])
        desc.append(dict(outcome=name,label=label,experienced=g,group='Experienced' if g else 'Less experienced',
            n=len(vals),mean=vals.mean(),sd=vals.std(ddof=1),median=np.median(vals),
            q25=np.quantile(vals,.25),q75=np.quantile(vals,.75),ci_low=ci[0],ci_high=ci[1]))
    exp,less=groups[1][:,j],groups[0][:,j]
    test=mannwhitneyu(exp,less,alternative='two-sided',method='asymptotic',use_continuity=True)
    ci=np.quantile(diffboot[:,j],[.025,.975])
    comp.append(dict(outcome=name,label=label,n_experienced=len(exp),n_less_experienced=len(less),
        mean_difference=exp.mean()-less.mean(),ci_low=ci[0],ci_high=ci[1],
        U=float(test.statistic),rank_biserial=2*test.statistic/(len(exp)*len(less))-1,p_raw=test.pvalue))
desc=pd.DataFrame(desc);comp=pd.DataFrame(comp)
order=np.argsort(comp.p_raw.to_numpy(),kind='stable');adjust=np.empty(len(comp))
adjust[order]=np.minimum(1,np.maximum.accumulate(comp.p_raw.to_numpy()[order]*(len(comp)-np.arange(len(comp)))))
comp['p_holm']=adjust
comp['family_size']=len(comp)
desc.to_csv(OUT/'group_descriptives.csv',index=False)
comp.to_csv(OUT/'group_comparisons.csv',index=False)
table=comp.copy()
for g,title in [(0,'less_experienced'),(1,'experienced')]:
    q=desc.loc[desc.experienced.eq(g)].set_index('outcome')
    for col in ['mean','sd','median','q25','q75']:
        table[f'{title}_{col}']=table.outcome.map(q[col])
table.to_csv(OUT/'manuscript_performance_table.csv',index=False)
sensitivity=[]
for outcome in ['overall','ordinary_run_mean','ordinary_run_median']:
    vals={g:pt.loc[pt.experienced.eq(g),outcome].to_numpy() for g in [0,1]}
    sensitivity.append({'outcome':outcome,'less_experienced_mean':vals[0].mean(),
      'experienced_mean':vals[1].mean(),'difference':vals[1].mean()-vals[0].mean(),
      'purpose':'descriptive weighting or participant-summary sensitivity; no additional significance test'})
pd.DataFrame(sensitivity).to_csv(OUT/'descriptive_sensitivity.csv',index=False)

# Independent arithmetic checks: direct source aggregation, pairwise ranks and
# Holm implementation, without reading any legacy result as an analysis input.
direct={}
for row in records:direct.setdefault((int(row['Subject']),int(row['level'])),[]).append(row['performance'])
assert all(abs(sum(v)/len(v)-wide.loc[s,l])<1e-9 for (s,l),v in direct.items())
for j in range(len(names)):
    x,y=groups[1][:,j],groups[0][:,j]
    u=sum(float(a>b)+.5*float(a==b) for a in x for b in y)
    assert abs(u-comp.loc[j,'U'])<1e-12
for rank,idx in enumerate(order):
    want=min(1,max((len(comp)-k)*comp.loc[order[k],'p_raw'] for k in range(rank+1)))
    assert abs(want-comp.loc[idx,'p_holm'])<1e-12
assert len(d)==419 and len(pt)==35 and len(groups[0])==24 and len(groups[1])==11
assert np.isfinite(diffboot).all()

colors={0:'#B56622',1:'#17677A'}
markers={0:'o',1:'s'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
    'axes.labelsize':10,'axes.titlesize':11,'axes.titleweight':'bold',
    'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#6B7280','axes.labelcolor':'#25303B',
    'text.color':'#25303B','xtick.color':'#25303B','ytick.color':'#25303B',
    'grid.color':'#E6E9EC','grid.linewidth':.7,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
fmt=FuncFormatter(lambda x,pos:f'{x:,.0f}')
def finish(ax):
    ax.yaxis.set_major_formatter(fmt);ax.grid(axis='y');ax.set_axisbelow(True)
    ax.tick_params(length=3)
def savefig(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=600 if ext=='png' else None,
                    facecolor='white',bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(8.4,4.1),gridspec_kw={'width_ratios':[.95,1.15]})
fig.subplots_adjust(left=.095,right=.985,bottom=.21,top=.86,wspace=.27)
jitter=np.random.default_rng(A.seed+1)
for g in [0,1]:
    vals=groups[g][:,0];q=desc.query('outcome == "overall" and experienced == @g').iloc[0]
    axes[0].scatter(g+jitter.uniform(-.15,.15,len(vals)),vals,s=27,
        color=colors[g],marker=markers[g],alpha=.65,edgecolor='white',linewidth=.4,zorder=3)
    axes[0].errorbar(g+.25,q['mean'],yerr=[[q['mean']-q.ci_low],[q.ci_high-q['mean']]],
        fmt=markers[g],color=colors[g],mfc='white',mec=colors[g],mew=1.8,
        ms=7,capsize=4,elinewidth=1.8,zorder=4)
axes[0].set_xticks([0,1],['Less experienced\n<1,000 h; n = 24','Experienced\n≥1,000 h; n = 11'])
axes[0].set_xlim(-.4,1.55);axes[0].set_ylabel('Recorded performance score')
axes[0].set_title('A   Overall participant scores',loc='left',pad=13)
for g in [0,1]:
    q=desc.loc[desc.experienced.eq(g)&desc.outcome.isin(names[1:5])].set_index('outcome').loc[names[1:5]]
    xx=np.arange(1,5)+(g-.5)*.07
    axes[1].errorbar(xx,q['mean'],yerr=[q['mean']-q.ci_low,q.ci_high-q['mean']],
        fmt=markers[g]+'-',color=colors[g],mfc='white' if g==0 else colors[g],
        mew=1.4,ms=6,capsize=4,lw=1.5,elinewidth=1.3,
        label='Less experienced' if g==0 else 'Experienced',zorder=3)
axes[1].set_xticks([1,2,3,4],['1','2','3','4']);axes[1].set_xlim(.65,4.35)
axes[1].set_xlabel('Recorded task level');axes[1].set_title('B   Scores by task level',loc='left',pad=13)
for ax in axes:
    finish(ax);ax.set_ylim(0,max(9000,math.ceil(pt.overall.max()/1000)*1000));ax.yaxis.set_major_locator(MultipleLocator(2000))
axes[1].legend(frameon=False,loc='upper left',fontsize=9,handlelength=2.3)
fig.text(.095,.035,'Dots in A represent participants. Open summary markers and bars show means and marginal 95% confidence intervals.',fontsize=8,color='#4B5563')
savefig(fig,'figure_performance_context')

fig,ax=plt.subplots(figsize=(8.2,4.8))
fig.subplots_adjust(left=.27,right=.77,bottom=.18,top=.89)
yy=np.arange(8)[::-1]
ax.axvline(0,color='#4B5563',lw=1)
ax.axhspan(2.5,7.5,color='#F3F6F7',zorder=-2)
for j,r in comp.iterrows():
    color='#17677A' if j<5 else '#6B7280'
    ax.errorbar(r.mean_difference,yy[j],xerr=[[r.mean_difference-r.ci_low],[r.ci_high-r.mean_difference]],
        fmt='o' if j<5 else 's',color=color,ms=6,capsize=3,elinewidth=1.5,zorder=3)
    ax.text(1.03,yy[j],f'{r.p_holm:.3f}',transform=ax.get_yaxis_transform(),va='center',fontsize=9)
ax.set_yticks(yy,labels);ax.set_ylim(-.6,7.6);ax.set_xlim(-4000,2000)
ax.xaxis.set_major_formatter(fmt);ax.xaxis.set_major_locator(MultipleLocator(1000))
ax.set_xlabel('Mean difference in recorded performance score\nExperienced minus less experienced')
ax.grid(axis='x');ax.set_axisbelow(True)
ax.text(1.03,1.02,'Holm-adjusted p',transform=ax.transAxes,fontsize=9)
ax.set_title('Experience-group contrasts',loc='left',pad=15)
fig.text(.04,.035,'Bars: marginal 95% participant-bootstrap intervals. P-values: two-sided Mann–Whitney tests, adjusted across all eight contrasts.',fontsize=8,color='#4B5563')
savefig(fig,'figure_performance_contrasts')

audit={'source_path':str(SOURCE),'source_sha256':sha(SOURCE),'sheet':'data',
 'rows':len(d),'columns':len(headers),'participants':len(pt),'experienced_participants':len(groups[1]),
 'less_experienced_participants':len(groups[0]),'numeric_text_performance_values':text_values,
 'missing_or_nonfinite_performance':0,'duplicate_subject_run_keys':0,'imputed_values':0,
 'removed_rows':0,'altered_task_labels':0,'performance_range':[d.performance.min(),d.performance.max()],
 'unequal_condition_cells':pc.loc[pc.n_runs.ne(3),['Subject','level','n_runs']].to_dict('records'),
 'score_definition_status':'Local performance-column formula and units not independently verified; neutral score label used.',
 'outcome_definition':'Mean within participant and level, then equal-weight mean across four levels.',
 'comparison_family':names,'inference':'Two-sided asymptotic Mann-Whitney with continuity/tie correction; Holm across 8 comparisons.',
 'intervals':'Marginal percentile 95% intervals from whole-participant vectors sampled within experience group.',
 'bootstrap_draws':A.draws,'seed':A.seed,'exploratory':True,
 'classifiers_retrained':False,'performance_used_in_classifier_selection':False}
(OUT/'data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
receipt={'status':'passed','checks':['direct source aggregation agrees with dataframe means',
 'Mann-Whitney U agrees with explicit pair counting','Holm adjustment independently reconstructed',
 '419 runs and35participants retained','group counts24and11','all bootstrap replicates finite'],
 'source_sha256':sha(SOURCE),'script_sha256':sha(__file__)}
(OUT/'verification_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
manifest={'python':platform.python_version(),'executable':sys.executable,'numpy':np.__version__,
 'pandas':pd.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,
 'scientific_deps':A.scientific_deps,'source_sha256':sha(SOURCE),'script_sha256':sha(__file__),
 'plan_sha256':sha(Path(__file__).with_name('analysis_plan.md')),
 'outputs':{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(table[['label','less_experienced_mean','experienced_mean','mean_difference','ci_low','ci_high','p_holm']].to_string(index=False))
