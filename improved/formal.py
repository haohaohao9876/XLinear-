"""Run from project root with .venv/Scripts/python -B improved/formal.py"""
from run import ROOT, OUT, RUNS, VARIANTS, config, Model, torch, np
import pandas as pd
import hashlib, json, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
F=ROOT/'results/improved/formal'
A=ROOT/'results/analysis'
seeds=[2025,2026,2027]
def read(p): return json.loads(p.read_text(encoding='utf8'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    git=['git','-C',str(ROOT/'original/XLinear')]
    head=subprocess.check_output(git+['rev-parse','HEAD']).decode().strip()
    assert head=='8398e656e945da84a79e8b2f64af8f3f68842e19' and not subprocess.check_output(git+['status','--short'])
    files=['datasets/ETTh1.csv','datasets/weather.csv','original/XLinear/models/XLinear.py','improved/models/RAF_XLinear.py','improved/run.py','reproduction/run.py']
    hashes={p:digest(ROOT/p) for p in files}
    for p in files[:2]: assert hashes[p].upper() in (ROOT/'ENVIRONMENT.md').read_text(encoding='utf8')
    cfg={k:read(OUT/k/'config.json') for k in RUNS}
    frozen=dict(git=head,sha256=hashes,configs=cfg,seeds=seeds,variants=list(VARIANTS.values()),interop=1,
                selection='minimum validation MSE only',curves='OT seed 2025 windows 0,N//2,N-1',benchmark='first 16 test windows per task, 10 warmups, 50 timed forwards, eval, no grad')
    F.mkdir(exist_ok=True)
    file=F/'protocol.json'
    if file.exists(): assert read(file)==frozen
    else: file.write_text(json.dumps(frozen,indent=2))
def jobs():
    for k,(ds,h,*_) in RUNS.items():
        for seed in seeds:
            for i,flags in enumerate(VARIANTS):
                a=config(ds,h,*flags,seed)
                if not i: p=OUT/a.baseline
                elif h==96 and seed==2025: p=F.parent/'pilot'/f'PILOT-{i+3*(ds=="Weather"):02}'
                else: p=F/a.experiment
                yield a,p
def check(a,p):
    c=read(p/'config.json')
    expected=vars(a).copy()
    expected['experiment']=p.name.split('_')[0] if a.model=='XLinear' else p.name
    if a.model=='XLinear':
        for k in ['baseline','use_residual_gating','use_adaptive_fusion']: expected.pop(k)
    assert c==expected,(p,{k:(c.get(k),expected.get(k)) for k in set(c)|set(expected) if c.get(k)!=expected.get(k)})
    for f in ['run.log','prediction_samples.csv']: assert (p/f).stat().st_size
    m=read(p/'metrics.json')
    log=pd.read_csv(p/'training_log.csv')
    assert np.isfinite(log.values).all() and len(log)==m['Epochs'] and log.Validation_Loss.iloc[m['Best_Epoch']-1]==log.Validation_Loss.min()
    assert len(log)==a.train_epochs or len(log)-m['Best_Epoch']==a.patience
    assert m.get('Seed',a.random_seed)==a.random_seed
    net=Model(a)
    net.load_state_dict(torch.load(p/'checkpoint.pth',map_location='cpu',weights_only=True))
    assert all(torch.isfinite(x).all() for x in net.parameters())
    assert sum(x.numel() for x in net.parameters())==m['Parameters']==m['Trainable_Parameters']
    y,g=[np.load(p/(s+'.npy')) for s in ['predictions','ground_truth']]
    assert y.shape==g.shape==(m['Test_Windows'],a.pred_len,1) and np.isfinite(y).all() and np.isfinite(g).all()
    assert np.array_equal(g,np.load(OUT/a.baseline/'ground_truth.npy'))
    if a.use_adaptive_fusion: assert np.isfinite(np.load(p/'fusion_weights.npy')).all()
    assert np.mean((y-g)**2)==m['MSE'] and np.mean(abs(y-g))==m['MAE']
    return m,log
def event(a,p,status,detail=''):
    line=json.dumps([time.strftime('%F %T'),a.experiment,str(p),status,detail])
    with (F/'events.jsonl').open('a') as f: print(line,file=f)
    print(line,flush=True)
def train(pair):
    a,p=pair
    try:
        event(a,p,'Running')
        cmd=[sys.executable,'-B','improved/run.py','--dataset',a.dataset,'--pred-len',str(a.pred_len),'--seed',str(a.random_seed),'--out',str(p.parent)]
        if a.use_residual_gating: cmd.append('--rg')
        if a.use_adaptive_fusion: cmd.append('--aff')
        subprocess.run(cmd,cwd=ROOT,check=True)
        check(a,p)
        event(a,p,'Completed')
    except BaseException:
        event(a,p,'Failed',traceback.format_exc())
        raise
def main():
    freeze()
    queue=[]
    for a,p in jobs():
        if p.parent!=F or (p/'metrics.json').exists():
            check(a,p)
            event(a,p,'Verified')
        else:
            if p.exists():
                archived=p.with_name(p.name+'_interrupted_'+str(time.time_ns()))
                p.rename(archived)
                event(a,archived,'Interrupted')
            event(a,p,'Pending')
            queue.append((a,p))
    with ThreadPoolExecutor(4) as pool:
        for h in (96,192):
            list(pool.map(train,[pair for pair in queue if pair[0].pred_len==h]))
if __name__=='__main__': main()

