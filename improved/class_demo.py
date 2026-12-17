"""Read-only CPU classroom demonstration. Run from the project root."""
from analyze_formal import data, load, jobs, torch, np, pd, A


@torch.no_grad()
def main():
    print(f"PyTorch {torch.__version__} | CPU | threads={torch.get_num_threads()}")
    z, dates = data("ETTh1")
    x = z.unfold(0, 96, 1).transpose(1, 2)
    print("ETTh1 | seed 2025 | 96 steps -> 96 steps | OT")
    print("First forecast time:", dates[0])
    print("Model          Parameters     MSE         MAE       Max replay diff")
    example = {}
    for a, folder in jobs():
        if (a.dataset, a.pred_len, a.random_seed) != ("ETTh1", 96, 2025):
            continue
        net = load(a, folder)
        b = a.batch_size
        n = (len(z) - 191) // b * b
        truth = z[96:, -1].unfold(0, 96, 1)[:n].numpy()
        pred = torch.cat([net(x[i:i+b].contiguous()) for i in range(0, n, b)]).numpy()
        np.testing.assert_array_equal(truth, np.load(folder/'ground_truth.npy')[:, :, 0])
        delta = np.max(abs(pred - np.load(folder/'predictions.npy')))
        assert delta < 1e-6, delta
        diff = pred[:, :, 0] - truth
        count = sum(p.numel() for p in net.parameters())
        print(f"{a.model:<14} {count:>8}    {np.mean(diff**2):.8f}  {np.mean(abs(diff)):.8f}  {delta:.2g}", flush=True)
        example[a.model] = pred[0, :5, 0]
    print(f"Verified {n} windows per model. First window, standardized OT:")
    print(pd.DataFrame(dict(Step=range(1, 6), Truth=truth[0, :5], **example)).to_string(index=False))
    print("\nSaved results | 3 seeds | RAF vs XLinear | positive = lower error (%)")
    rates = pd.read_csv(A/'improvement_summary.csv')
    print(rates.loc[rates.Model == 'RAF-XLinear',
                    ['Dataset','Prediction_Length','MSE_Improvement_pct','MAE_Improvement_pct']]
          .round(4).to_string(index=False))


if __name__ == '__main__':
    main()
