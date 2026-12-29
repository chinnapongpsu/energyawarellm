"""Generate tables of local results for the LaTeX manuscript after analyze.py and electricity.py."""
import csv
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def read(filename):
    with (R/'results'/filename).open() as f:
        return list(csv.DictReader(f))
def write(name,caption,cols,heading,body,wide=True):
    env,width=(r'table*',r'\textwidth') if wide else (r'table',r'\columnwidth')
    dest=R/'results'/(name+'.tex')
    front=[r'\begin{'+env+'}[tbp]',r'\caption{'+caption+r'}\label{tab:'+name+'}',r'\centering'+('' if wide else r'\setlength{\tabcolsep}{3pt}'),
           r'\begin{tabular*}{'+width+r'}{@{\extracolsep{\fill}}'+cols+'@{}}',r'\toprule',heading+r'\\',r'\midrule']
    dest.write_text('\n'.join(front+body+[r'\bottomrule',r'\end{tabular*}',r'\end{'+env+'}'])+'\n')
def fmt(r,key,n=1):
    return f"{float(r[key]):,.{n}f}"
def card(r):
    return 'RTX 3050' if r['card']=='3050' else 'RTX 5060 Ti'
def line(row):
    return ' & '.join(row)+r'\\'
rows=read('costs.csv')
body=[line([card(r),r['model'],r['correct'],fmt(r,'seconds',2),fmt(r,'tokens'),fmt(r,'J_per_item'),
            fmt(r,'kJ_per_correct',3),fmt(r,'failed_pct'),fmt(r,'wall_est_J')]) for r in rows]
write('costs',r'Fixed model choices on the same 100 GSM8K questions. Time, output tokens and energy are means per request. Energy per correct answer includes all attempts. Wrong gives the percentage of total CPU and GPU energy spent on incorrect answers. The last column uses the mean plug power of a complete run.',
      'llrrrrrrr',r'Card & Model & Correct & Time (s) & Tokens & CPU + GPU (J) & kJ/correct & Wrong (\%) & Wall est. (J)',body)
rows=read('choices.csv')
fees={(v['card'],v['small'],v['large']):v for v in read('electricity.csv')}
def step(r):return r['smaller']+r' $\to$ '+r['larger']
def span(r,key,n=1):return fmt(r,key+'_lo',n)+' to '+fmt(r,key+'_hi',n)
body=[line([card(r),step(r),fmt(r,'saving_pct'),span(r,'saving'),r['net'],span(r,'net',0),
           fmt(r,'extra_kJ'),fmt(r,'kJ_per_net',2),fmt(fees[r['card'],r['smaller'],r['larger']],'THB_per_net',5)]) for r in rows]
write('choices',r'Full workload comparisons on GSM8K. Saving is the reduction in CPU and GPU energy when using the smaller model throughout, relative to the larger model. Net gain counts the additional correct answers when moving to the larger model. The last two columns give additional component energy and estimated electricity expense per net gain. The latter uses socket power at an illustrative 4 THB/kWh.',
      'llrrrrrrr',r'Card & Step & Saving (\%) & 95\% interval & Net gain & 95\% interval & Extra (kJ) & kJ/gain & THB/gain',body)
adjacent={('0.8B','2B'),('2B','4B'),('4B','9B')}
groups=read('outcomes.csv')
body=[]
for r in rows:
    if (r['smaller'],r['larger']) not in adjacent: continue
    counts=[v['count'] for v in groups if all(v[k]==r[k] for k in ('card','smaller','larger'))]
    body.append(line([card(r)[4:],step(r),*counts,fmt(r,'saving_both_pct'),span(r,'both')]))
write('matched',r'Paired GSM8K outcomes for adjacent model sizes. The four counts cover all 100 questions. L and S denote questions that only the larger or only the smaller model solved. Saving is the energy saved by the smaller model on the questions both models solved, with its 95\% interval.',
      'llrrrrrr',r'Card & Step & Both & L & S & None & Saving (\%) & Interval',body,wide=False)
body=[]
for r in read('multipliers.csv'):
    if r['task']=='GSM8K': body.append(line([card(r),step(r),*[fmt(r,k,2) for k in ('GPU','combined','wall_est')]]))
write('boundaries',r'Energy per GSM8K request of the larger model divided by that of the smaller model. Combined includes the CPU package and the GPU board. Wall is an estimate from the mean plug power.',
      'llrrr',r'Card & Step & GPU & Combined & Wall',body,wide=False)
