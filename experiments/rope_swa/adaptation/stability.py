"""Offline replication of the SWA frequency peak check from per-validation-row sums.

Run python3 -B stability.py in a sibling of drop78/ and sparse_swa/.
Each pooled statistic combines A,B and individual amplitudes using visible-pair
weights, before evaluating hypot and rho. Only SWA layers enter this check.
"""
from pathlib import Path
import csv, json
import numpy as np

HERE = Path(__file__).resolve().parent
SWA = (1, 2, 3, 5, 6)
INPUTS = [('partial47172', 7, 'sparse_swa'), ('drop78', 9, 'drop78')]


def save(filename, rows):
    with (HERE / filename).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    summaries, checks, per_head, by_frequency = [], [], [], []
    identity = None
    for model, target, directory in INPUTS:
        with np.load(HERE.parent / directory / 'amplitudes' / (model+'.npz'),allow_pickle=False) as z:
            meta = json.loads(str(z['metadata']))
            data = z['sums'][:, [l-1 for l in SWA]].reshape(32,60,304)
            counts = z['counts'][:, [l-1 for l in SWA], 0]
        assert meta['mode']==model and meta['steps']==3815 and meta['full_layer']==4
        assert meta['columns'][:3]==['sum_A[16]', 'sum_B[16]', 'sum_C[16]']
        samples = meta['rows']
        fingerprint = [samples, meta['validation_sha256'], meta['validation_rows_sha256']]
        if identity is None: identity = fingerprint
        assert identity==fingerprint
        n = np.array([int(r['local_pairs']) for r in samples])
        assert n.sum()==195817384 and np.all(n[:,None]==counts)
        source = np.array([r['source'] for r in samples])
        freqs = np.array([i for i in range(16) if model!='drop78' or i not in (7,8)])
        for layer in SWA:
            assert meta['active_pairs_by_layer'][layer-1]==[[i,i+16] for i in freqs]
        k = list(freqs).index(target)
        def estimate(sums, weight):
            x = sums / weight
            C = np.hypot(x[...,freqs], x[...,16+freqs])
            mu = x[...,32+freqs]
            assert np.all(mu>0) and np.all(C<=mu+1e-8)
            rho = C/mu
            other = np.delete(C,k,axis=-1).max(axis=-1)
            return dict(C=C,mu=mu,rho=rho,peak=freqs[C.argmax(axis=-1)],
                        mu_peak=freqs[mu.argmax(axis=-1)],margin=C[...,k]/other)
        rows = estimate(data,n[:,None,None])
        row_wins = rows['peak']==target
        total = estimate(data.sum(0),n.sum())
        loo = estimate(data.sum(0)[None,:,:]-data,(n.sum()-n)[:,None,None])
        groups = {'all':np.ones(32,dtype=bool),**{s:source==s for s in sorted(set(source))}}
        for label, mask in groups.items():
            pooled = estimate(data[mask].sum(axis=0),n[mask].sum())
            won = pooled['peak']==target
            hits = row_wins[mask].sum(1)
            entry = dict(model=model,target_i=target,source=label,n_rows=int(mask.sum()),
                         pairs_per_head=int(n[mask].sum()),pooled_heads=int(won.sum()),
                         all_rows_won_heads=int(row_wins[mask].all(0).sum()),
                         no_rows_won_heads=int((~row_wins[mask].any(0)).sum()),
                         min_heads_per_row=int(hits.min()),max_heads_per_row=int(hits.max()),
                         row_head_wins=int(hits.sum()),row_head_total=int(mask.sum()*60),
                         pooled_individual_amplitude_wins=int((pooled['mu_peak']==target).sum()),
                         pooled_rho_median=float(np.median(pooled['rho'][:,k])),
                         winning_rho_median=float(np.median(pooled['rho'][won,k])),
                         winning_C_over_runner_up_median=float(np.median(pooled['margin'][won])),
                         winning_C_over_runner_up_min=float(pooled['margin'][won].min()))
            summaries.append(entry)
            print(model,label,'pooled',entry['pooled_heads'],'every row',entry['all_rows_won_heads'],
                  'range',int(hits.min()),int(hits.max()),'row × head',entry['row_head_wins'])
            for j,i in enumerate(freqs):
                by_frequency.append(dict(model=model,source=label,i=int(i),
                    head_count=60,wins=int((pooled['peak']==i).sum()),
                    individual_amplitude_wins=int((pooled['mu_peak']==i).sum()),
                    mean_C=float(pooled['C'][:,j].mean()),mean_individual_amplitude=float(pooled['mu'][:,j].mean()),
                    median_rho=float(np.median(pooled['rho'][:,j])),
                    sum_C_over_sum_individual_amplitude=float(pooled['C'][:,j].sum()/pooled['mu'][:,j].sum())))
        for j,sample in enumerate(samples):
            checks.append(dict(model=model,target_i=target,order=j,source=source[j],row=int(sample['row']),
                local_pairs=int(n[j]),winning_heads=int(row_wins[j].sum()),
                winning_individual_amplitude_heads=int((rows['mu_peak'][j]==target).sum()),
                target_winner_disagreements_vs_all=int((row_wins[j]!=(total['peak']==target)).sum()),
                peak_disagreements_vs_all=int((rows['peak'][j]!=total['peak']).sum()),
                leave_one_row_out_winning_heads=int((loo['peak'][j]==target).sum())))
        for j in range(60):
            per_head.append(dict(model=model,layer=SWA[j//12],head=j%12,kv_head=(j%12)//3,
                peak_i=int(total['peak'][j]),individual_amplitude_peak_i=int(total['mu_peak'][j]),target_i=target,
                target_C=float(total['C'][j,k]),target_individual_amplitude=float(total['mu'][j,k]),
                target_rho=float(total['rho'][j,k]),C_over_best_other=float(total['margin'][j]),
                winning_rows=int(row_wins[:,j].sum()),
                peak_i_agreeing_rows=int((rows['peak'][:,j]==total['peak'][j]).sum()),
                leave_one_row_out_wins=int((loo['peak'][:,j]==target).sum()),
                row_peaks_in_manifest_order=' '.join(map(str,rows['peak'][:,j]))))
    save('stability.csv',summaries)
    save('stability_rows.csv',checks)
    save('stability_heads.csv',per_head)
    save('stability_frequencies.csv',by_frequency)


if __name__ == '__main__': main()
