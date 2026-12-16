import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix, precision_recall_fscore_support

LABELS=['negative','neutral','positive']
BINARY=['negative','positive']

def evaluate(t,p):
    assert len(t)==377 and t.review_id.is_unique and p.review_id.is_unique
    assert t.sentiment.value_counts().to_dict()=={'positive':243,'negative':111,'neutral':23}
    assert t.place_id.nunique()==46 and t.split.eq('test').all()
    d=t.merge(p,on='review_id',how='left',validate='one_to_one',suffixes=('','_prediction'),indicator=True)
    assert d._merge.eq('both').all() and d.place_id.eq(d.place_id_prediction).all()
    assert d.model_version.eq('revifood-sentiment-v1').all()
    assert d.sentiment_label.isin(LABELS).all() and d.is_uncertain.isin([0,1]).all() and d.confidence.between(0,1).all()
    gate=d.is_uncertain.eq(0)
    assert (d.loc[gate,'confidence']>=.97).all() and d.loc[gate,'sentiment_label'].isin(BINARY).all()
    def metrics(x,mask):
        y=x.sentiment; pred=x.sentiment_label; out=pred.where(mask,'excluded'); ya=y[mask]; pa=pred[mask]
        neutral=y.eq('neutral'); n=int(mask.sum()); correct=int((ya==pa).sum())
        prec,rec,f1,support=precision_recall_fscore_support(y,out,labels=LABELS,zero_division=0)
        return dict(total=len(x),accepted=n,excluded=len(x)-n,correct_accepted=correct,incorrect_accepted=n-correct,coverage=n/len(x),accepted_accuracy=correct/n if n else None,overall_accuracy=correct/len(x),overall_macro_f1=float(f1_score(y,out,labels=LABELS,average='macro',zero_division=0)),selective_binary_macro_f1=float(f1_score(ya,pa,labels=BINARY,average='macro',zero_division=0)) if n else None,neutral_leakage_count=int((neutral&mask&pred.isin(BINARY)).sum()),neutral_total=int(neutral.sum()),neutral_leakage_rate=float((neutral&mask&pred.isin(BINARY)).sum()/neutral.sum()) if neutral.any() else None,per_class={l:dict(precision=float(a),recall=float(b),f1=float(c),support=int(s)) for l,a,b,c,s in zip(LABELS,prec,rec,f1,support)},confusion_matrix=confusion_matrix(y,out,labels=LABELS+['excluded']).tolist()[:3])
    results={'E7d_raw_label_proxy':metrics(d,pd.Series(True,index=d.index)),'non_neutral_baseline':metrics(d,d.sentiment_label.isin(BINARY)),'E9d':metrics(d,gate),'E9d_by_language':{str(k):metrics(x,x.is_uncertain.eq(0)) for k,x in d.groupby('detected_language')},'matrix_columns':LABELS+['excluded'],'matrix_rows':LABELS,'evaluation_type':'retrospective_previous_heldout_weak_labels','limitations':['Stored predictions, not fresh inference','Raw-label baseline assumes no model failures as reported by export; no independent verification of agreement from CSV','Policy selected after prior test results were seen','Star-derived labels, not independently human-verified']}
    return results

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--test',default='Milestone3/sentiment/held_out_test.csv'); ap.add_argument('--predictions',default='Milestone3/sentiment/sentiment_predictions.csv'); ap.add_argument('--output',default='Milestone3/sentiment/e10_metrics.json'); a=ap.parse_args()
    result=evaluate(pd.read_csv(a.test),pd.read_csv(a.predictions)); Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
