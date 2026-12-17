"""Run directly from the project root with -B."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from improved.run import ROOT, OUT, VARIANTS, Experiment, config, Model, clock, torch, np, csv
from models.XLinear import Model as Official


def check(ds, h):
    base = config(ds, h, False, False)
    _, loader = Experiment(base)._get_data('train')
    x, y, *_ = next(iter(loader))
    x, y = x.float(), y.float()[:, -h:, -1:]
    assert x.shape == (base.batch_size, 96, base.enc_in)
    ref = Official(base).eval()
    ref.load_state_dict(torch.load(OUT/base.baseline/'checkpoint.pth', weights_only=True, map_location='cpu'))
    n = sum(p.numel() for p in ref.parameters())
    for rg, aff in VARIANTS:
        a = config(ds, h, rg, aff)
        torch.manual_seed(2025)
        m = Model(a).eval()
        diff = ''
        if not (rg or aff):
            m.load_state_dict(ref.state_dict(), strict=True)
            with torch.no_grad():
                pred, truth = m(x), ref(x)
                torch.testing.assert_close(pred, truth, atol=1e-7, rtol=1e-6)
                diff = (pred-truth).abs().max().item()
        with torch.no_grad():
            for _ in range(10):
                m(x)
            times = []
            for _ in range(50):
                start = clock()
                m(x)
                times.append((clock()-start)*1000)
        m.train()
        b = m.backbone
        values = {}
        def capture(module, inputs, output):
            en = inputs[0].chunk(2, -1)[0]
            t = output.chunk(2, -1)[0]
            values['en_absmax'] = en.detach().abs().max().item()
            values['t_absmax'] = (t+en if rg else t).detach().abs().max().item()
        handle = b.temproal.register_forward_hook(capture)
        opt = torch.optim.Adam(m.parameters(), lr=a.learning_rate)
        pred = m(x)
        handle.remove()
        assert pred.shape == y.shape == (a.batch_size, h, 1)
        loss = torch.nn.functional.mse_loss(pred, y)
        assert torch.isfinite(loss)
        loss.backward()
        norm = torch.nn.utils.get_total_norm([p.grad for p in m.parameters()], error_if_nonfinite=True)
        assert norm > 0
        if aff:
            w = b.fusion.alpha
            assert w.shape == (a.batch_size,1,1) and ((w > 0) & (w < 1)).all() and w.std() > 0
            assert all(p.grad.norm() > 0 for p in b.fusion.parameters())
            values.update(alpha_std=w.std().item(), aff_grad=b.fusion.net[2].weight.grad.norm().item())
        old = m.head[1].weight.detach().clone()
        opt.step()
        assert not torch.equal(old, m.head[1].weight)
        assert all(torch.isfinite(p).all() for p in m.parameters())
        count = sum(p.numel() for p in m.parameters())
        assert count == n + 33*aff
        yield dict(dataset=ds, horizon=h, model=a.model, batch=len(x), total=count,
                   trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                   growth_pct=100*(count-n)/n, median_ms=np.median(times), max_error=diff,
                   loss=loss.item(), grad=norm.item(), **values)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2025)
    rows = [r for ds in ('ETTh1','Weather') for h in (96,192) for r in check(ds,h)]
    with (ROOT/'results/improved/tests.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[-1].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'passed')
