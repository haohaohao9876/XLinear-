"""Replay training shuffle without optimization to inspect Weather first batches."""
from run import ROOT, config, Experiment, torch, np, csv

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.manual_seed(2025)
a = config('Weather', 96, True, False)
exp = Experiment(a)
_, train = exp._get_data('train')
_, val = exp._get_data('val')
folder = ROOT/'results/improved'
raw = np.loadtxt(ROOT/'datasets/weather.csv', delimiter=',', encoding='utf8',
                 skiprows=1, usecols=-1)
raw = raw[:int(.7*len(raw))]
print('Train OT -9999 count', (raw == -9999).sum())

# Weather-96 has one nonzero dropout per training batch, none in eval.
drop = exp.model.backbone.projection[1]
state = torch.get_rng_state()
drop(torch.ones(32,21,1024))
after = torch.get_rng_state()
torch.set_rng_state(state)
small = torch.ones(1)
drop(small)
same = torch.equal(after, torch.get_rng_state())
torch.set_rng_state(state)
dummy = small if same else torch.ones(32,21,1024)
with (folder/'weather_batches.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['Epoch','HistoryMinus9999','FutureMinus9999','FirstBatchGradReplay'])
    for epoch in range(1, 21):
        it = iter(train)
        x, y, *_ = next(it)
        grad = ''
        if epoch in (1,5):
            if epoch == 5:
                exp.model.load_state_dict(torch.load(folder/'pilot/PILOT-04/checkpoint.pth',
                                                     map_location='cpu', weights_only=True))
            exp.model.zero_grad()
            loss = (exp.model(x.float()) - y.float()[:, -96:, -1:]).square().mean()
            loss.backward()
            grad = torch.nn.utils.get_total_norm([p.grad for p in exp.model.parameters()]).item()
        else:
            drop(dummy)
        row = [epoch, int((x[:,:,-1] < -20).sum()), int((y[:,-96:,-1] < -20).sum()), grad]
        print(row)
        w.writerow(row)
        for _ in range(len(train)-1):
            drop(dummy)
        next(iter(val))
