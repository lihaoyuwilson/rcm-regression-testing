"""Class-level chance for pre-update culprit voting, with tie-aware scoring."""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd


def modes(values):
    counts = values.value_counts()
    return tuple(sorted(counts[counts == counts.max()].index))


def analyze(archive, output, seed=3407, trials=10000):
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        r = pd.read_csv(z.open('outputs/update_seed42/old_test_regressions.csv'))
        t = pd.read_csv(z.open('processed/cve_25_22/train.csv'))
        m = json.load(z.open('processed/cve_25_22/manifest.json'))
        reference = pd.read_csv(z.open('outputs/ariful_analysis/rq2_dominant_destinations.csv'))
    names = {v:k for k,v in m['label_to_id'].items()}
    candidates = list(m['incoming_cwes'])
    eligible = r[r.old_correct == 1].copy()
    flips = eligible[(eligible.negative_flip == 1) & eligible.updated_prediction.map(names).isin(candidates)]
    # Counts depend on the data split (Ariful's export had 10,261 eligible tests and 710 incoming flips).
    assert r.cve_id.is_unique and len(eligible) > 0 and len(flips) > 0
    print(f'{len(eligible)} eligible tests, {len(flips)} incoming-destination flips')
    rows=[]
    for old_id,g in eligible.groupby('true_label'):
        f=flips[flips.true_label==old_id]
        if f.empty: continue
        p=tuple(names[i] for i in modes(g.predicted_culprit))
        a=tuple(names[i] for i in modes(f.updated_prediction))
        assert len(p)==1, 'Single-label guessing baselines require unique predicted modes.'
        rows.append(dict(Old_CWE=names[old_id], Eligible_samples=len(g), Incoming_flips=len(f), Predicted_dominant=p[0], Actual_dominant=', '.join(a), Match=bool(set(p)&set(a)), Prediction_tie=False, Actual_tie=len(a)>1))
    d=pd.DataFrame(rows)
    pd.testing.assert_frame_equal(d,reference,check_dtype=False)
    counts=t[t.cwe_id.isin(candidates)].cwe_id.value_counts().reindex(candidates,fill_value=0)
    weights=counts/counts.sum()
    rng=np.random.default_rng(seed)
    summary=[]; per_class=[]; null_rows=[]
    for group,g in [('All old CWEs with incoming flips',d),('Old CWEs with >=10 incoming flips',d[d.Incoming_flips>=10])]:
        g=g.reset_index(drop=True); n=len(g)
        actual=[set(a.split(', ')) for a in g.Actual_dominant]
        pred=g.Predicted_dominant.to_numpy()
        matrix=np.array([[p in a for p in pred] for a in actual],dtype=bool)
        observed=int(np.diag(matrix).sum()); expected_uniform=np.array([len(a)/len(candidates) for a in actual]); expected_weighted=np.array([weights.loc[sorted(a)].sum() for a in actual]); expected_perm=matrix.mean(axis=1)
        null=np.array([matrix[np.arange(n),rng.permutation(n)].sum() for _ in range(trials)])
        assert observed==int(g.Match.sum())
        summary.append(dict(Group=group,Classes=n,Observed_matches=observed,Observed_rate=observed/n,Uniform_expected_rate=expected_uniform.mean(),Uniform_expected_matches=expected_uniform.sum(),Training_frequency_expected_rate=expected_weighted.mean(),Training_frequency_expected_matches=expected_weighted.sum(),Permutation_expected_rate=expected_perm.mean(),Permutation_expected_matches=expected_perm.sum(),Permutation_simulated_rate=null.mean()/n,Permutation_null_2_5=np.quantile(null/n,.025),Permutation_null_97_5=np.quantile(null/n,.975),Permutation_exceedances=int((null>=observed).sum()),Permutation_p=(1+(null>=observed).sum())/(trials+1),Permutation_trials=trials,Seed=seed,Observed_to_permutation_ratio=(observed/n)/expected_perm.mean(),Unique_actual_mode_classes=int((~g.Actual_tie).sum()),Unique_actual_mode_matches=int((g.Match&~g.Actual_tie).sum())))
        for j,row in g.iterrows():
            per_class.append({**row.to_dict(),'Group':group,'Uniform_match_probability':expected_uniform[j],'Training_frequency_match_probability':expected_weighted[j],'Permutation_match_probability':expected_perm[j]})
        null_rows.extend(dict(Group=group,Trial=i+1,Matches=int(v),Rate=v/n) for i,v in enumerate(null))
    pd.DataFrame(summary).to_csv(output/'rq2_class_chance_summary.csv',index=False)
    pd.DataFrame(per_class).to_csv(output/'rq2_class_chance_details.csv',index=False)
    pd.DataFrame(null_rows).to_csv(output/'rq2_class_chance_permutations.csv',index=False)
    print(pd.DataFrame(summary).round(6).to_string(index=False))
    return pd.DataFrame(summary)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,required=True); ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=3407); ap.add_argument('--trials',type=int,default=10000)
    args=ap.parse_args(); analyze(args.archive,args.output_dir,args.seed,args.trials)
