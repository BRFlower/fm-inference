"""Replay the six frozen OT-CFM solvers. Run from the repository root."""
import argparse
import json
import statistics
import time
import zipfile
from pathlib import Path

import torch

from followup import atomic_json, freeze, load_baseline, read_json, rig
from midpoint_crossbudget import noise_panel
from midpoint_frontier import sample_fixed
from midpoint_search import smoke_run
from numerics import velocity
from reporting import write_csv
from study import sync


def generate(field, noise, plan, batch, chunk):
    def integrate(x):
        if plan["name"].startswith("Euler"):
            n = plan["nfe"]
            for i in range(n):
                x = x + velocity(field, x, i/n, chunk) / n
            return x
        return sample_fixed(field, x, plan, chunk)

    return torch.cat([integrate(x) for x in noise.split(batch)])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "run"))
    parser.add_argument("--device")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("fm-checkpoints"))
    parser.add_argument("--fid-cache", type=Path, default=Path("fm-checkpoints/fid"))
    parser.add_argument("--cifar-root", type=Path, default=Path("fm-checkpoints/cifar10"))
    args = parser.parse_args()
    smoke = args.stage == "smoke"
    device = torch.device(args.device or ("cpu" if smoke else "cuda"))
    out = args.out or Path("runs") / ("rk-smoke" if smoke else "rk-audit")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("results/fm-rk-audit-results.zip") as archive:
        plans = json.loads(archive.read("solvers.json"))
        original = json.loads(archive.read("config.json"))
    if smoke:
        cfg, protocol, checkpoint, *_ = smoke_run()
    else:
        cfg, protocol, checkpoint, *_ = load_baseline("results/fm-v4-results.zip")
        if checkpoint != original["checkpoint"] or protocol != original["protocol"]:
            raise ValueError("Audit model or FID protocol differs")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    batch, chunk = cfg["fid_batch"], cfg["chunk"]
    total, window, blocks = (128, 64, 2) if smoke else (50000, 4096, 6)
    freeze(out/"config.json", dict(smoke=smoke, device=str(device), torch=str(torch.__version__),
           gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
           plans=plans, seeds=original["seeds"], total=total, batch=batch, chunk=chunk,
           checkpoint=checkpoint, protocol=protocol))
    field, feature, distance = rig(cfg, protocol, checkpoint, args, device)

    for name, plan in plans.items():
        calls = []

        def counted(x, t):
            calls.append(len(x))
            return field(x, t)

        generate(counted, noise_panel(batch, batch, 205999).to(device), plan, batch, chunk)
        if sum(calls) != plan["nfe"] * batch:
            raise ValueError(f"Wrong number of evaluations for {name}")

    def timed(x, name):
        sync(device)
        start = time.perf_counter()
        y = generate(field, x, plans[name], batch, chunk)
        sync(device)
        ms = (time.perf_counter() - start) * 1000 / len(x)
        if not torch.isfinite(y).all():
            raise FloatingPointError(name)
        return y, ms

    rows = []
    for i, seed in enumerate(original["seeds"]):
        noise = noise_panel(total, batch, seed).to(device)
        for name in (list(plans) if i == 0 else list(reversed(plans))):
            path = out/f"{seed}_{name}.json"
            if not path.exists():
                print(f"Generating {name}, seed {seed}", flush=True)
                y, ms = timed(noise, name)
                features = []
                for x in y.split(batch):
                    pixels = (x.reshape(-1, 3, 32, 32)*127.5+128).clamp(0, 255).to(torch.uint8)
                    features.append(feature(pixels).float().cpu())
                fid = float(distance(torch.cat(features).numpy()))
                atomic_json(path, dict(name=name, seed=seed, n=total, nfe=plans[name]["nfe"],
                                       fid=fid, ms_image=ms, smoke=smoke))
                del y
            rows.append(read_json(path))
            write_csv(out/"metrics.csv", rows)
        del noise

    pairs = []
    for ref in plans:
        if ref == "RK32":
            continue
        path = out/f"paired_{ref}.json"
        if not path.exists():
            gains = []
            for i in range(blocks+1):
                x = noise_panel(window, batch, 205200+window+i).to(device)
                order = [ref, "RK32"] if i % 2 else ["RK32", ref]
                times = {k: timed(x, k)[1] for k in order}
                if i:
                    gains.append(100*(1-times["RK32"]/times[ref]))
            atomic_json(path, dict(reference=ref, candidate="RK32", median_pct=statistics.median(gains),
                                   blocks=blocks, n=window, savings_pct=gains, smoke=smoke))
        pairs.append(read_json(path))
        write_csv(out/"paired.csv", pairs)
    print("Synthetic smoke test only" if smoke else "Full audit complete", out)


if __name__ == "__main__":
    main()
