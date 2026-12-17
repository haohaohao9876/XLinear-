"""Independent OT reconstruction, checkpoint replay and matched CPU timings."""
from formal import *
from models.XLinear import Model as Official
from sklearn.preprocessing import StandardScaler
from functools import lru_cache
P=A/'plot_data'
K=['Dataset','Prediction_Length','Model']
def write(df,name,where=A):
    df.to_csv(where/(name+'.csv'),index=False,encoding='utf-8-sig')
@lru_cache(None)
def data(ds):
    name,n,start,end=('ETTh1.csv',8640,11520,14400) if ds=='ETTh1' else ('weather.csv',36887,42157,52696)
    raw=pd.read_csv(ROOT/'datasets'/name)
    assert raw.columns[-1]=='OT'
    v=raw.iloc[:,1:].to_numpy()
    z=StandardScaler().fit(v[:n]).transform(v[start-96:end])
    return torch.from_numpy(z).float(),raw.date.to_numpy()[start:end]
def load(a,p):
    net=(Official if a.model=='XLinear' else Model)(a)
    net.load_state_dict(torch.load(p/'checkpoint.pth',map_location='cpu',weights_only=True))
    return net.eval()
def corr(x,y):
    if np.ptp(x) and np.ptp(y): return np.corrcoef(x,y)[0,1]
@torch.no_grad()
def replay(a,p,key):
    z,dates=data(a.dataset)
    h,b=a.pred_len,a.batch_size
    g=np.load(p/'ground_truth.npy')[:,:,0]
    y=np.load(p/'predictions.npy')[:,:,0]
    n=(len(z)-96-h+1)//b*b
    np.testing.assert_array_equal(g,z[96:,-1].unfold(0,h,1)[:n].numpy())
    sample=pd.read_csv(p/'prediction_samples.csv')
    idx=sample.Sample_Index.values,sample.Step.values-1
    assert len(sample)==3*h and sample.Variable.eq('OT').all()
    for col,v in [('Ground_Truth',g),('Prediction',y)]:
        np.testing.assert_array_equal(sample[col].astype('float32'),v[idx])
    net=load(a,p)
    cache={}
    def hook(mod,inputs,out):
        t=out.chunk(2,-1)[0]
        en=inputs[0].chunk(2,-1)[0]
        cache['Raw_Gated_Abs']=t.abs().mean((1,2))
        cache['Output_Abs']=(t+en if a.use_residual_gating else t).abs().mean((1,2))
    net.backbone.temproal.register_forward_hook(hook)
    def weight(mod,inputs,out): cache['Temporal_Sigmoid']=out.chunk(2,-1)[0].mean((1,2))
    net.backbone.temproal.weight.register_forward_hook(weight)
    x=z.unfold(0,96,1).transpose(1,2)
    blocks=[]
    for i in range(0,n,b):
        pred=net(x[i:i+b].contiguous())
        if a.use_adaptive_fusion: cache['Alpha']=net.backbone.fusion.alpha.flatten()
        blocks.append(torch.stack([pred[:,:,0].sub(torch.from_numpy(y[i:i+b])).abs().amax(1),*cache.values()],1))
    vals=torch.cat(blocks).numpy()
    assert np.isfinite(vals).all() and vals[:,0].max()<1e-6,(p,vals[:,0].max())
    r=pd.DataFrame(vals[:,1:],columns=cache.keys())
    err=np.square(y-g).mean(1)
    gs=dict(**key,Windows=n,Replay_Max_Error=vals[:,0].max(),Output_SD=r.Output_Abs.std(),Output_MSE_r=corr(r.Output_Abs,err),
            **r[['Temporal_Sigmoid','Raw_Gated_Abs','Output_Abs']].mean().to_dict())
    fs=dist=None
    if a.use_adaptive_fusion:
        w=r.Alpha
        old=np.load(p/'fusion_weights.npy')
        np.testing.assert_allclose(w[:len(old)],old,atol=1e-6)
        fs=dict(**key,Windows=n,Mean=w.mean(),SD=w.std(),Min=w.min(),P05=w.quantile(.05),Median=w.median(),P95=w.quantile(.95),Max=w.max(),
                Extreme_Fraction=((w<=.05)|(w>=.95)).mean(),Alpha_MSE_r=corr(w,err))
        dist=pd.DataFrame(dict(**key,Sample_Index=np.arange(n),Date=dates[:n],Alpha=w,Window_MSE=err))
    curves=[]
    if a.random_seed==2025:
        for i in (0,n//2,n-1):
            curves.append(pd.DataFrame(dict(**key,Sample_Index=i,Step=np.arange(1,h+1),Date=dates[i:i+h],Variable='OT',Ground_Truth=g[i],Prediction=y[i])))
    return gs,fs,dist,curves

@torch.no_grad()
def bench(pairs):
    rows=[]
    for j in range(0,len(pairs),4):
        group=pairs[j:j+4]
        a=group[0][0]
        z,_=data(a.dataset)
        x=z.unfold(0,96,1).transpose(1,2)[:16].contiguous()
        nets=[load(c,p) for c,p in group]
        for rep in range(-10,50):
            for off in range(4):
                i=(off+rep)%4
                start=time.perf_counter_ns()
                nets[i](x)
                ms=(time.perf_counter_ns()-start)/1e6
                if rep>=0: rows.append(dict(Dataset=a.dataset,Prediction_Length=a.pred_len,Model=group[i][0].model,Seed=a.random_seed,Repeat=rep+1,Batch_ms=ms))
    return pd.DataFrame(rows)

def collect(pairs):
    rows,gates,weights,dists,losses,curves=[],[],[],[],[],[]
    for a,p in pairs:
        m,log=check(a,p)
        key=dict(Dataset=a.dataset,Prediction_Length=a.pred_len,Model=a.model,Seed=a.random_seed)
        gs,fs,dist,cs=replay(a,p,key)
        gates.append(gs)
        if fs: weights.append(fs); dists.append(dist)
        curves.extend(cs)
        losses.append(log.assign(**key))
        source='New' if p.parent==F else 'Pilot' if p.parent.name=='pilot' else 'Reproduction'
        baseline=read(OUT/a.baseline/'metrics.json')['Parameters']
        delta=m['Parameters']-baseline
        assert delta==33*a.use_adaptive_fusion
        m.update(key,Input_Length=96,Residual_Gating=a.use_residual_gating,Adaptive_Fusion=a.use_adaptive_fusion,
                 Added_Parameters=delta,Growth_pct=100*delta/baseline,Threads=4,Interop=1,Device='cpu',
                 Best_Validation=m.get('Best_Validation',log.Validation_Loss.min()),Status='Completed',
                 Result_Source=source,Path=p.relative_to(ROOT).as_posix(),Checkpoint_SHA256=digest(p/'checkpoint.pth'))
        rows.append(m)
        print('Replay OK',p.name,flush=True)
    return pd.DataFrame(rows),pd.DataFrame(gates),pd.DataFrame(weights),pd.concat(dists),pd.concat(losses),pd.concat(curves)

def summarize(df,timing):
    grouped=df.groupby(K,sort=False)
    s=grouped.agg(N=('Seed','size'),MSE_mean=('MSE','mean'),MSE_sd=('MSE','std'),MAE_mean=('MAE','mean'),MAE_sd=('MAE','std'),
                  Training_s=('Training_Time','mean'),Test_forward_s=('Inference_Time','mean'),Epoch_s=('Average_Epoch_Time','mean'),
                  Epochs_mean=('Epochs','mean'),Parameters=('Parameters','first'),Trainable_Parameters=('Trainable_Parameters','first'),
                  Added_Parameters=('Added_Parameters','first'),Growth_pct=('Growth_pct','first')).reset_index()
    assert len(s)==16 and s.N.eq(3).all()
    t=timing.groupby(K).Batch_ms.agg(['mean','median','std','count']).add_prefix('Batch_ms_').reset_index()
    s=s.merge(t,on=K)
    write(s,'comparison_summary')
    ab=s.copy()
    for metric in ['MSE','MAE','Batch_ms']:
        col=metric+'_mean'
        ref=ab.groupby(K[:2])[col].transform('first')
        ab[metric+'_Improvement_pct']=100*(ref-ab[col])/ref
        ab[metric+'_Delta']=ab[col]-ref
    paired=df[K+['Seed','MSE','MAE']].copy()
    for col in ['MSE','MAE']:
        paired[col+'_Delta']=paired[col]-paired.groupby(K[:2]+['Seed'])[col].transform('first')
    write(paired,'paired_differences')
    eff=ab[K+['Parameters','Trainable_Parameters','Added_Parameters','Growth_pct','Training_s','Epoch_s','Epochs_mean','Test_forward_s','Batch_ms_mean','Batch_ms_median','Batch_ms_std','Batch_ms_count']].copy()
    eff['Latency_change_pct']=-ab.Batch_ms_Improvement_pct
    write(eff,'efficiency_summary')
    imp=ab.loc[ab.Model!='XLinear',K+['MSE_Improvement_pct','MAE_Improvement_pct','MSE_Delta','MAE_Delta']]
    write(imp,'improvement_summary')
    ab=ab.drop(columns=['Batch_ms_Improvement_pct','Batch_ms_Delta'])
    for metric in ['MSE','MAE']:
        for variant,tag in [('R-XLinear','vs_R'),('A-XLinear','vs_A')]:
            col=metric+'_mean'
            ref=ab.loc[ab.Model==variant].set_index(K[:2])[col]
            ab[metric+'_'+tag]=ab[col]-ref.reindex(pd.MultiIndex.from_frame(ab[K[:2]])).values
    write(ab,'ablation_summary')
    for metric in ['MSE','MAE']:
        write(s[K+[metric+'_mean',metric+'_sd','N']],metric.lower(),P)
        write(imp[K+[metric+'_Improvement_pct']],metric.lower()+'_improvement',P)
    write(ab,'ablation',P)
    write(eff[K+['Parameters','Trainable_Parameters','Added_Parameters','Growth_pct']],'parameters',P)
    write(eff[K+['Training_s','Epoch_s','Epochs_mean']],'training_time',P)
    write(eff[K+['Batch_ms_mean','Batch_ms_median','Batch_ms_std','Batch_ms_count']],'inference_time',P)
    write(s[K+['N','MSE_mean','MSE_sd','MAE_mean','MAE_sd']],'error_bars',P)

def main():
    freeze()
    pairs=list(jobs())
    assert len(pairs)==len(set(p for a,p in pairs))==48
    assert all((p/'metrics.json').exists() for a,p in pairs)
    P.mkdir(exist_ok=True,parents=True)
    df,g,w,d,l,c=collect(pairs)
    assert not df.duplicated(K+['Seed']).any()
    assert len(w)==24 and len(g)==48
    write(df,'all_experiments')
    write(df[K+['Seed','Path','Result_Source','Status','Checkpoint_SHA256']],'manifest',F)
    write(g,'gate_statistics_summary')
    write(g,'gates',P)
    write(w,'fusion_weight_summary')
    write(d,'fusion_distribution',P)
    write(l,'loss',P)
    idx=['Dataset','Prediction_Length','Seed','Sample_Index','Step','Date','Variable','Ground_Truth']
    wide=c.pivot(index=idx,columns='Model',values='Prediction').reset_index()
    assert not wide.isna().any().any() and len(wide)==1728
    write(wide,'prediction_curves',P)
    timing=bench(pairs)
    write(timing,'timing_trials')
    summarize(df,timing)
    freeze()
if __name__=='__main__': main()
