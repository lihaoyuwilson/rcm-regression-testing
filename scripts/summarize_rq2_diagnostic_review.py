"""Recompute diagnostic review summary from submitted rating pairs (no training)."""
import argparse
import pandas as pd
import numpy as np

def kappa(a,b):
    a,b=np.asarray(a),np.asarray(b)
    p=(a==b).mean()
    e=sum((a==r).mean()*(b==r).mean() for r in ('Y','N','U'))
    return (p-e)/(1-e) if e<1 else None

def summarize(d):
    assert len(d)==30 and d.Review_ID.is_unique and d.Category.value_counts().eq(10).all()
    rows=[]
    for name,g in list(d.groupby('Category',sort=True))+[('Overall',d)]:
        row={'Category':name,'Sample_n':len(g)}
        for i in (1,2):
            a,b=g[f'R{i}_Rating_A'],g[f'R{i}_Rating_B']
            assert a.isin(['Y','N','U']).all() and b.isin(['Y','N','U']).all()
            p=pd.Series(np.where(g.Original_side=='A',b,a),index=g.index)
            assert p.eq(g[f'R{i}_Predicted_support']).all()
            for label,code in [('Supported','Y'),('Not_supported','N'),('Unclear','U')]:
                row[f'R{i}_{label}']=int(p.eq(code).sum())
            row[f'R{i}_Both_supported']=int((a.eq('Y')&b.eq('Y')).sum())
        a,b=g.R1_Predicted_support,g.R2_Predicted_support
        eq=a.eq(b)
        row.update(Both_reviewers_support=int((eq&a.eq('Y')).sum()),Both_reviewers_not_support=int((eq&a.eq('N')).sum()),Both_reviewers_unclear=int((eq&a.eq('U')).sum()),Disagreements=int((~eq).sum()),Agreement_rate=float(eq.mean()),Cohens_kappa_predicted=kappa(a,b),Cohens_kappa_all_candidate_ratings=kappa(pd.concat([g.R1_Rating_A,g.R1_Rating_B]),pd.concat([g.R2_Rating_A,g.R2_Rating_B])))
        rows.append(row)
    return pd.DataFrame(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    summarize(pd.read_csv(a.input)).to_csv(a.output,index=False)
