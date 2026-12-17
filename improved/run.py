"""CPU MS experiments. Training and evaluation adapted from reproduction/run.py."""
import argparse
import csv
import json
import random
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.run import OUT, RUNS, Exp_Main, EarlyStopping, adjust_learning_rate, MAE, MSE, peak_mib, save, np, torch
from improved.models.RAF_XLinear import Model

VARIANTS = {(False, False): 'XLinear', (True, False): 'R-XLinear',
            (False, True): 'A-XLinear', (True, True): 'RAF-XLinear'}


class Experiment(Exp_Main):
    def _build_model(self):
        return Model(self.args).float()


def config(ds, h, rg, aff, seed=2025, length=96):
    name = next(k for k, v in RUNS.items() if v[:2] == (ds, h))
    a = SimpleNamespace(**json.loads((OUT/name/'config.json').read_text()))
    a.model = VARIANTS[rg, aff]
    a.use_residual_gating, a.use_adaptive_fusion = rg, aff
    a.seq_len, a.random_seed = length, seed
    a.label_len = min(length, 48)
    a.threads = torch.get_num_threads()
    a.root_path = str(ROOT/'datasets')
    a.python, a.torch_version = sys.version, torch.__version__
    a.baseline = name if seed == 2025 else f'{name}_{seed}'
    a.experiment = f'{a.model}_{ds}_{length}_{h}_{seed}'
    return a


@torch.no_grad()
def diagnostics(model, loader, folder):
    b = model.backbone
    rows, weights = [], []
    def capture(name):
        def hook(module, inputs, out):
            rows.append([i, name, out.min().item(), out.mean().item(), out.max().item(), out.std().item()])
        return hook
    handles = [gate.weight.register_forward_hook(capture(name))
               for name, gate in [('temporal', b.temproal), ('cross', b.cross)]]
    for i, (x, *_) in enumerate(loader):
        model(x.float())
        if b.fusion is not None:
            weights.extend(b.fusion.alpha.flatten().tolist())
        if i == 7:
            break
    for handle in handles:
        handle.remove()
    with (folder/'gate_statistics.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Batch', 'Gate', 'Min', 'Mean', 'Max', 'Std'])
        w.writerows(rows)
    if weights:
        np.save(folder/'fusion_weights.npy', np.array(weights, dtype=np.float32))


def run(a, folder):
    seed, h, bs, patience = a.random_seed, a.pred_len, a.batch_size, a.patience
    save(folder/'config.json', vars(a))
    print(a)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    exp = Experiment(a)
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
                if len(losses) == 1:
                    grad = torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None], error_if_nonfinite=True)
                    print('First batch gradient norm', grad.item())
                opt.step()
            fit = clock()-tick
            tr = np.mean(losses)
            vl = exp.vali(valid, val, loss_fn)
            if not np.isfinite([tr, vl]).all():
                raise ValueError('Non-finite loss')
            if model.backbone.fusion is not None:
                alpha = model.backbone.fusion.alpha
                print('Last validation batch alpha min/mean/max/std', alpha.min().item(), alpha.mean().item(), alpha.max().item(), alpha.std().item())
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
    metrics.update(Seed=seed, Device='cpu', Threads=a.threads, Interop=1, Best_Validation=float(stop.val_loss_min))
    diagnostics(model, loader, folder)
    print(metrics)
    save(folder/'metrics.json', metrics)




def execute(a, out):
    folder = out.resolve()/a.experiment
    if any(folder.is_relative_to(path.resolve()) for path in
           (OUT, ROOT/'original', ROOT/'datasets', ROOT/'reproduction')):
        raise ValueError('Protected project directory')
    folder.mkdir(parents=True, exist_ok=False)
    print('Starting', folder, flush=True)
    with (folder/'run.log').open('w', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            run(a, folder)
        except BaseException:
            traceback.print_exc()
            raise
    print('Completed', folder, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['ETTh1','Weather'], default='ETTh1')
    p.add_argument('--seq-len', type=int, default=96)
    p.add_argument('--pred-len', type=int, choices=[96,192], default=96)
    p.add_argument('--seed', type=int, default=2025)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--rg', action='store_true')
    p.add_argument('--aff', action='store_true')
    p.add_argument('--out', type=Path, default=ROOT/'results/improved/runs')
    p.add_argument('--pilot', type=int, choices=range(1,7))
    p.add_argument('--check', action='store_true', help='Build only')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    a = config(args.dataset, args.pred_len, args.rg, args.aff, args.seed, args.seq_len)
    if args.pilot:
        i = args.pilot - 1
        a = config(['ETTh1','Weather'][i//3], 96, *list(VARIANTS)[1+i%3])
        a.experiment = f'PILOT-{i+1:02}'
        args.out = ROOT/'results/improved/pilot'
    if args.check:
        print(a.experiment, sum(v.numel() for v in Model(a).parameters()))
    else:
        execute(a, args.out)
