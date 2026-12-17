"""CPU-only runner for the official XLinear MS scripts."""
import argparse
import csv
import ctypes
import json
import random
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/reproduction'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'original/XLinear'))
import numpy as np
import torch
from exp.exp_main import Exp_Main
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import MAE, MSE

# dataset, horizon, d_model, t_ff, embedding/head dropout, patience, epochs, batch
RUNS = {
    'EXP-01': ('ETTh1', 96, 512, 128, 0., .2, 5, 30, 32),
    'EXP-02': ('Weather', 96, 1024, 256, .1, 0., 3, 20, 32),
    'EXP-03': ('ETTh1', 192, 512, 512, .1, .7, 100, 30, 16),
    'EXP-04': ('Weather', 192, 128, 128, .1, 0., 3, 30, 32),
}


def peak_mib():
    # Windows PROCESS_MEMORY_COUNTERS, first two DWORDs then eight SIZE_Ts
    buf = (ctypes.c_size_t * 9)()
    if ctypes.sizeof(ctypes.c_size_t) != 8:
        raise RuntimeError('Expected Windows x64')
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(buf), ctypes.sizeof(buf)):
        raise ctypes.WinError()
    return buf[1] / 2**20


def save(file, data):
    file.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')


def run(name, seed, folder):
    ds, h, d, t, emb, head, patience, epochs, bs = RUNS.get(name, RUNS['EXP-01'])
    c = 7 if ds == 'ETTh1' else 21
    a = SimpleNamespace(
        experiment=name, dataset=ds, data='ETTh1' if c == 7 else 'custom',
        root_path=str(ROOT / 'datasets'), data_path='ETTh1.csv' if c == 7 else 'weather.csv',
        model='XLinear', features='MS', target='OT', seq_len=96, label_len=48, pred_len=h,
        enc_in=c, d_model=d, t_ff=t, c_ff=c, usenorm=1, embed='timeF', freq='h',
        t_dropout=0., c_dropout=0., embed_dropout=emb, head_dropout=head,
        patience=patience, train_epochs=1 if name == 'smoke' else epochs, batch_size=bs,
        learning_rate=.0001, pct_start=.3, lradj='type3', optimizer='Adam', loss='MSE',
        random_seed=seed, device='cpu', threads=torch.get_num_threads(), num_workers=0,
        use_gpu=False, use_multi_gpu=False, use_amp=False, dtype='float32',
        drop_last=True, shuffle=['train', 'val'], scale='train StandardScaler',
        torch_version=torch.__version__, python=sys.version)
    save(folder/'config.json', vars(a))
    print(a)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    exp = Exp_Main(a)
    model = exp.model
    assert exp.device.type == 'cpu'
    _, train = exp._get_data('train')
    valid, val = exp._get_data('val')
    stop = EarlyStopping(patience, verbose=True)
    opt = exp._select_optimizer()
    loss_fn = exp._select_criterion()
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, steps_per_epoch=len(train), pct_start=a.pct_start,
        epochs=a.train_epochs, max_lr=a.learning_rate)
    start = clock()
    with (folder/'training_log.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch','Train_Loss','Validation_Loss','Learning_Rate','Epoch_Time','Train_Only_Time'])
        for epoch in range(1, a.train_epochs+1):
            tick = clock()
            model.train()
            lr = opt.param_groups[0]['lr']
            losses = []
            for x, y, *_ in train:
                opt.zero_grad()
                loss = loss_fn(model(x.float()), y.float()[:, -h:, -1:])
                losses.append(loss.item())
                loss.backward()
                opt.step()
            fit = clock()-tick
            tr = np.mean(losses)
            vl = exp.vali(valid, val, loss_fn)
            if not np.isfinite([tr, vl]).all():
                raise ValueError('Non-finite loss')
            if vl <= stop.val_loss_min:
                best = epoch
            stop(vl, model, str(folder))
            row = [epoch, tr, vl, lr, clock()-tick, fit]
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
            if stop.early_stop:
                print('Early stopping')
                break
            adjust_learning_rate(opt, scheduler, epoch, a)
    duration = clock()-start
    peak = peak_mib()
    model.load_state_dict(torch.load(folder/'checkpoint.pth', map_location='cpu', weights_only=True))
    test, loader = exp._get_data('test')
    model.eval()
    preds, actual = [], []
    elapsed = 0.
    with torch.no_grad():
        for x, y, *_ in loader:
            x = x.float()
            tick = clock()
            pred = model(x)
            elapsed += clock()-tick
            preds.append(pred.numpy())
            actual.append(y.float()[:, -h:, -1:].numpy())
    p, g = np.concatenate(preds), np.concatenate(actual)
    assert p.shape == g.shape == (len(loader)*bs,h,1)
    np.save(folder/'predictions.npy', p)
    np.save(folder/'ground_truth.npy', g)
    with (folder/'prediction_samples.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Sample_Index','Step','Variable','Ground_Truth','Prediction'])
        for i in (0, len(p)//2, len(p)-1):
            for j in range(h):
                w.writerow([i,j+1,'OT',g[i,j,0],p[i,j,0]])
    metrics = dict(MSE=float(MSE(p,g)), MAE=float(MAE(p,g)),
                   Parameters=sum(v.numel() for v in model.parameters()),
                   Trainable_Parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
                   Training_Time=duration, Epochs=epoch, Average_Epoch_Time=duration/epoch,
                   Best_Epoch=best, Inference_Time=elapsed, Peak_Working_Set_MiB=peak,
                   Test_Windows=len(p), OT_mean=test.scaler.mean_[-1], OT_scale=test.scaler.scale_[-1])
    print(metrics)
    save(folder/'metrics.json', metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+', choices=['smoke', *RUNS])
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for name in args.names:
        folder = args.out / (name if args.seed == 2025 else f'{name}_{args.seed}')
        folder.mkdir(parents=True, exist_ok=False)
        print('Starting', folder, flush=True)
        with (folder/'run.log').open('w', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                run(name, args.seed, folder)
            except BaseException:
                traceback.print_exc()
                raise
        print((folder/'metrics.json').read_text(), flush=True)
