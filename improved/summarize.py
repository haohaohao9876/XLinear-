"""Verify saved arrays against metrics and the original test windows."""
import csv
import json
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).resolve().parents[1]/'results'
PILOT = RESULTS/'improved/pilot'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def row(i):
    folder = PILOT/f'PILOT-{i:02}'
    r = dict(ID=folder.name, Status='Missing')
    if not (folder/'metrics.json').exists():
        if (folder/'run.log').exists():
            log = (folder/'run.log').read_text(errors='replace')
            r['Status'] = 'Failed' if 'Traceback' in log else 'Incomplete'
        return r
    c = read(folder/'config.json')
    base = RESULTS/'reproduction'/c['baseline']
    m = read(folder/'metrics.json')
    ref = read(base/'metrics.json')
    original = read(base/'config.json')
    for key in original.keys() - {'experiment','model','python','root_path'}:
        assert c[key] == original[key], key
    for name in ('checkpoint.pth','run.log','prediction_samples.csv','gate_statistics.csv'):
        assert (folder/name).stat().st_size
    y = np.load(folder/'ground_truth.npy')
    p = np.load(folder/'predictions.npy')
    assert np.array_equal(y, np.load(base/'ground_truth.npy'))
    assert p.shape == y.shape and np.isfinite(p).all()
    d = p-y
    np.testing.assert_allclose([np.mean(d*d), np.mean(abs(d))], [m['MSE'],m['MAE']], rtol=1e-6)
    with (base/'training_log.csv').open() as f:
        val = min(float(l['Validation_Loss']) for l in csv.DictReader(f))
    with (folder/'training_log.csv').open() as f:
        history = list(csv.DictReader(f))
        assert len(history) == m['Epochs']
        np.testing.assert_allclose(min(float(l['Validation_Loss']) for l in history), m['Best_Validation'])
    r.update(Status='Completed', Model=c['model'], Dataset=c['dataset'], Baseline=c['baseline'],
             Base_Val=val, Base_MSE=ref['MSE'], Base_MAE=ref['MAE'], **m)
    for key in ('MSE','MAE','Average_Epoch_Time'):
        r[key+'_change_pct'] = (m[key]/ref[key]-1)*100
    if c['use_adaptive_fusion']:
        w = np.load(folder/'fusion_weights.npy')
        assert w.shape == (8*c['batch_size'],) and ((w>=0)&(w<=1)).all()
        r.update(AlphaMin=w.min(), AlphaMean=w.mean(), AlphaMax=w.max(), AlphaStd=w.std())
    return r


if __name__ == '__main__':
    rows = [row(i) for i in range(1,7)]
    with (PILOT/'pilot_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r['ID'], r['Status'], r.get('Best_Validation'), r.get('MSE'), r.get('MAE'))
