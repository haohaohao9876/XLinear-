"""Verify saved artifacts and regenerate the three tables without running inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run import OUT, ROOT, RUNS

PAPER = {'EXP-01': (.055,.178), 'EXP-02': (.001,.026),
         'EXP-03': (.071,.202), 'EXP-04': (.001,.029)}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify(folder, name, seed):
    a = read(folder/'config.json')
    m = read(folder/'metrics.json')
    ds,h,d,t,emb,head,patience,epochs,bs = RUNS[name]
    assert (a['dataset'],a['pred_len'],a['d_model'],a['t_ff'],a['embed_dropout'],
            a['head_dropout'],a['patience'],a['train_epochs'],a['batch_size']) == RUNS[name]
    assert a['device']=='cpu' and a['random_seed']==seed and a['seq_len']==96
    log = pd.read_csv(folder/'training_log.csv')
    assert len(log)==m['Epochs']<=epochs
    assert log.loc[log.Validation_Loss.eq(log.Validation_Loss.min()),'Epoch'].iloc[-1]==m['Best_Epoch']
    weights = torch.load(folder/'checkpoint.pth', map_location='cpu', weights_only=True)
    assert sum(x.numel() for x in weights.values()) == m['Parameters']==m['Trainable_Parameters']
    assert all(torch.isfinite(x).all() for x in weights.values())
    p,g = [np.load(folder/f'{key}.npy') for key in ('predictions','ground_truth')]
    ot = pd.read_csv(ROOT/'datasets'/a['data_path'],usecols=['OT']).OT.to_numpy()
    train, test = (ot[:8640],ot[11520:14400]) if ds=='ETTh1' else (
        ot[:int(len(ot)*.7)],ot[-int(len(ot)*.2):])
    expected = np.lib.stride_tricks.sliding_window_view((test-train.mean())/train.std(),h)
    n = len(expected)//bs*bs
    assert p.shape==g.shape==(n,h,1) and n==m['Test_Windows']
    assert np.isfinite(p).all()
    np.testing.assert_allclose(g[:,:,0],expected[:n],atol=1e-6)
    assert np.mean((p-g)**2)==m['MSE'] and np.mean(abs(p-g))==m['MAE']
    sample = pd.read_csv(folder/'prediction_samples.csv')
    assert len(sample)==3*h and sample.Variable.eq('OT').all()
    idx = (sample.Sample_Index.values,sample.Step.values-1,0)
    np.testing.assert_array_equal(sample.Ground_Truth.astype('float32'),g[idx])
    np.testing.assert_array_equal(sample.Prediction.astype('float32'),p[idx])
    print('Verified', folder.name, n)
    return m


def main(out):
    rows, papers = [], []
    for name,(ds,h,*_) in RUNS.items():
        for seed in (2025,2026,2027):
            folder = out/(name if seed==2025 else f'{name}_{seed}')
            row = dict(Experiment_ID=name, Model='XLinear', Dataset=ds, Input_Length=96,
                       Prediction_Length=h,Seed=seed,Device='cpu',Status='Not Started')
            if (folder/'metrics.json').exists():
                m = verify(folder,name,seed)
                row.update(m, Status='Completed')
            elif folder.exists():
                log = folder/'run.log'
                row['Status'] = 'Failed' if log.exists() and 'Traceback' in log.read_text() else 'Incomplete'
            rows.append(row)
            if seed==2025:
                mse,mae = PAPER[name]
                comp = dict(Dataset=ds, Prediction_Length=h, Seed=seed, Paper_MSE=mse,
                            Paper_MAE=mae, Source='XLinear PDF p.5 Table 2',
                            Configuration_Differences='MS OT 96 input, official script. CPU vs V100, workers 0 vs default 10, final test only. Paper rounded to 3 decimals.')
                if row['Status']=='Completed':
                    comp.update(Reproduced_MSE=m['MSE'], MSE_Difference=m['MSE']-mse,
                                Reproduced_MAE=m['MAE'], MAE_Difference=m['MAE']-mae)
                papers.append(comp)
    df = pd.DataFrame(rows)
    df.to_csv(out/'reproduction_summary.csv',index=False)
    pd.DataFrame(papers).to_csv(out/'paper_comparison.csv',index=False)
    done = df[df.Status=='Completed']
    if len(done):
        stats = done.groupby(['Experiment_ID','Dataset','Prediction_Length']).agg(
            N=('Seed','size'), MSE_mean=('MSE','mean'), MSE_std=('MSE','std'),
            MAE_mean=('MAE','mean'), MAE_std=('MAE','std'), Seconds_mean=('Training_Time','mean'))
        stats.to_csv(out/'seed_statistics.csv')


if __name__=='__main__':
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    main(parser.parse_args().out)
