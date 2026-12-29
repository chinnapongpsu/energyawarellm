"""Generate the hosted cost and routing tables. Run cost.py first."""
import csv, json
from pathlib import Path
R=Path(__file__).resolve().parent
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
def line(row):
    return ' & '.join(row)+r'\\'
def span(r,key,n=1):return fmt(r,key+'_lo',n)+' to '+fmt(r,key+'_hi',n)
body=[]
tasks={'gsm8k':'GSM8K','math5':'MATH','mmlu':'MMLU','mmlu_pro':'MMLU-Pro','all':'All'}
for r in read('hosted_cost.csv'):
    if r['task'] not in tasks:continue
    if r['task']=='all':body.append(r'\midrule')
    body.append(line([tasks[r['task']],fmt(r,'n',0),fmt(r,'small_correct',0),fmt(r,'large_correct',0),
                      fmt(r,'net',0),span(r,'net',0),fmt(r,'small_cost',4),fmt(r,'large_cost',4),
                      fmt(r,'saving_pct'),fmt(r,'both_pct'),fmt(r,'cost_per_net',5)]))
write('hosted',r'Hosted model choices. S and L denote 35B-A3B and Max. Charges use the units returned by the API. Saving uses L as the reference. Shared gives the percentage of the extra charge spent on questions both models answered correctly. The last column divides the extra charge by the net gain in correct answers.',
      'lrrrrrrrrrr',r'Task & Items & S correct & L correct & Gain & 95\% interval & S cost & L cost & Saving (\%) & Shared (\%) & Cost/gain',body)

# Routing at the main operating point (target loss of 2 points).
e=json.loads((R/'data'/'routing_eval.json').read_text())
hosted=next(r for r in read('hosted_cost.csv') if r['task']=='all')
n,small,large=e['n'],int(hosted['small_correct']),int(hosted['large_correct'])
cs,cl=float(hosted['small_cost']),float(hosted['large_cost'])
def row(name,q,auc):
    correct=round(n*q['answer_accuracy'])
    charge=(1-q['cost_saving'])*cl
    gain=f"{(charge-cs)/(correct-small):.5f}" if correct>small else '--'
    return line([name,auc,f"{100*q['share_small']:.1f}",f"{100*q['answer_accuracy']:.1f}",f"{100*q['accuracy_loss']:.1f}".replace('-','$-$'),
                 f"{100*q['cost_saving']:.1f}",gain])
zero=dict(share_small=0,answer_accuracy=e['acc_large'],accuracy_loss=0,cost_saving=0)
body=[row('Max only',zero,'--'),row('35B-A3B only',e['always_small'],'--'),r'\midrule']
for k,name in [('bert','BERT'),('source','Benchmark'),('surface','Text counts'),('tfidf','TF--IDF')]:
    body.append(row(name,e[k]['delta_0.02'],f"{e[k]['auc']:.2f}"))
body+=[r'\midrule',row('Ideal',e['ideal'],'1.00')]
write('routing',r'Routing between 35B-A3B and Max on 2,919 questions with a target loss of 2 points. Sent is the share of questions sent to 35B-A3B. Loss is in percentage points relative to Max. The last column gives the extra charge per additional correct answer relative to 35B-A3B. Ideal sends every question that 35B-A3B answers correctly to it. The cost of the classifier is not included.',
      'lrrrrrr',r'Selector & AUC & Sent (\%) & Acc. (\%) & Loss & Saving (\%) & Cost/gain',body,wide=False)
# Share of each benchmark among the questions with the highest BERT scores, at the BERT share above.
scores=[json.loads(x) for x in (R/'data'/'routing_scores.jsonl').open()]
m=round(n*e['bert']['delta_0.02']['share_small'])
top={r['id'] for r in sorted(scores,key=lambda r:-r['score_bert'])[:m]}
with (R/'results'/'bert_share_by_benchmark.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['benchmark','questions','share_sent_pct','auc_within'])
    for b in ('gsm8k','math5','mmlu','mmlu_pro'):
        ids=[r['id'] for r in scores if r['benchmark']==b]
        w.writerow([b,len(ids),round(100*sum(i in top for i in ids)/len(ids),1),round(e['by_source'][b]['bert_auc'],3)])
