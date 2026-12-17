r"""Read-only XLinear smoke test. Run with .venv\Scripts\python.exe -B check_env.py."""
import importlib
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "original" / "XLinear"
os.environ.setdefault("MPLBACKEND", "Agg")
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    print(sys.version, sys.executable, ROOT, flush=True)
    if sys.platform == "win32":
        import ctypes as ct
        try:
            driver = ct.WinDLL("nvcuda.dll")
            count, api = ct.c_int(), ct.c_int()
            status = driver.cuInit(0)
            if status == 0 and driver.cuDeviceGetCount(ct.byref(count)) == 0:
                driver.cuDriverGetVersion(ct.byref(api))
                print("CUDA driver API, devices:", api.value, count.value)
            else:
                print("CUDA driver unavailable, cuInit status:", status)
        except OSError as exc:
            print("CUDA driver unavailable:", exc)
    subprocess.run([sys.executable, "-m", "pip", "--version"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    for name in ("numpy", "pandas", "scipy", "sklearn", "matplotlib.pyplot", "torch"):
        importlib.import_module(name)
        package = "scikit-learn" if name == "sklearn" else name.split(".")[0]
        print(package, version(package))
    for line in (CODE / "requirements.txt").read_text().splitlines():
        if "==" in line:
            package, expected = line.strip().split("==")
            require(version(package).split("+")[0] == expected, line)

    import numpy as np
    import pandas as pd
    import torch
    from data_provider.data_factory import data_provider
    from exp.exp_main import Exp_Main  # also verify the experiment imports
    from models import XLinear

    print("Model:", XLinear.__file__, Exp_Main.__name__)
    torch.manual_seed(2025)
    print("CUDA build, available, devices:", torch.version.cuda,
          torch.cuda.is_available(), torch.cuda.device_count())
    devices = ["cpu"]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
            devices.append(f"cuda:{i}")
    else:
        print("WARNING: GPU tests skipped")

    with torch.inference_mode():
        for device in devices:
            a = torch.arange(4, device=device, dtype=torch.float32).reshape(2, 2)
            torch.testing.assert_close((a @ a).cpu(), torch.tensor([[2., 3.], [6., 11.]]))
            net = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(),
                                      torch.nn.Linear(4, 1)).to(device).eval()
            y = net(a)
            require(y.shape == (2, 1) and torch.isfinite(y).all(), device)
            print(device, "matmul and MLP OK")

        # First 96 -> 96 configuration in each script/forcast_exogenous script.
        for name, kind, channels, minutes, dim, head, embed in [
            ("ETTh1", "ETTh1", 7, 60, 512, 0.2, 0.0),
            ("weather", "custom", 21, 10, 1024, 0.0, 0.1),
        ]:
            path = ROOT / "datasets" / (name + ".csv")
            frame = pd.read_csv(path)
            require(frame.shape[1] == channels + 1 and frame.columns[0] == "date"
                    and frame.columns[-1] == "OT", str(path))
            dates = pd.to_datetime(frame.date, errors="raise")
            values = frame.iloc[:, 1:].to_numpy(dtype=float)
            bad = dates.diff().iloc[1:] != pd.Timedelta(minutes=minutes)
            counts = frame.iloc[:, 1:].eq(-9999).sum()
            print(name, frame.shape, dates.iloc[0], dates.iloc[-1],
                  "nulls", frame.isna().sum().sum(), "nonfinite", (~np.isfinite(values)).sum(),
                  "duplicates", dates.duplicated().sum(), "unit replacement chars",
                  sum("\ufffd" in col for col in frame.columns))
            for i in bad[bad].index[:10]:
                print("WARNING: interval", dates.iloc[i-1], dates.iloc[i])
            if counts.sum():
                print("WARNING: -9999", ascii(counts[counts > 0].to_dict()))
            require(dates.notna().all() and np.isfinite(values).all(), name)
            args = SimpleNamespace(
                root_path=str(path.parent), data_path=path.name, data=kind,
                seq_len=96, label_len=48, pred_len=96, features="MS", target="OT",
                batch_size=2, num_workers=0, freq="h", embed="timeF", enc_in=channels,
                d_model=dim, t_ff=dim // 4, c_ff=channels, usenorm=1,
                t_dropout=0, c_dropout=0, head_dropout=head, embed_dropout=embed)
            _, loader = data_provider(args, "test")
            x = next(iter(loader))[0].float()
            require(x.shape == (2, 96, channels), "unexpected input")
            model = XLinear.Model(args).eval()
            for device in devices:
                out = model.to(device)(x.to(device))
                require(out.shape == (2, 96, 1) and torch.isfinite(out).all(),
                        f"{name} {device} output invalid")
                print(name, device, tuple(x.shape), "->", tuple(out.shape), "finite")
    print("Smoke tests passed")


if __name__ == "__main__":
    main()
