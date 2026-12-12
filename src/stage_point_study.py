"""Compare RK2 stage states at matched network-query budgets."""

import argparse
import csv
import gzip
import itertools
import json
import math
import statistics
import time
import zipfile
from pathlib import Path

import torch

from numerics import rk4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--reference-steps", type=int, default=64, help="RK4 steps per unit time at the finer level")
    parser.add_argument("--seeds", type=int, nargs="+", default=[202711, 202712, 202713])
    parser.add_argument("--max-routes", type=int, default=18)
    parser.add_argument("--threads", type=int, default=2)
    return parser.parse_args()


def synthetic_fields():
    def smooth(x, t):
        return .22 * torch.tanh(x * (1 + t)) + .65 * torch.sin(.4 * x + 2.7 * t) - .11 * t * x

    def rotating(x, t):
        turn = torch.stack((-x[:, 1], x[:, 0]), dim=1)
        return (.5 + 3 * math.exp(-((t - .82) / .11)**2)) * turn + .13 * torch.sin(3 * x + t)

    def cancellation(x, t):
        return x - t*t

    return {"smooth": smooth, "late_rotation": rotating, "cancellation": cancellation}


def archive_json(name, entry):
    path = Path(__file__).resolve().parents[1] / "results" / name
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read(entry))


def load_field(directory, device):
    from image_model import ImageField, acquire, file_sha256, load_ema

    checkpoint = archive_json("fm-v4-results.zip", "otcfm_52/checkpoint.json")
    path = acquire("otcfm", directory, False, print)
    digest = file_sha256(path)
    if digest != checkpoint["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash differs from the project's v4 evaluation")
    return ImageField(load_ema(path, device)), digest


def reference(field, x, start, end, density):
    steps = max(1, math.ceil((end - start) * density))
    h = (end - start) / steps
    for step in range(steps):
        x = rk4(field, x, start + step * h, h, len(x))
    return x


def rms(x):
    return x.square().mean(dim=1).sqrt().cpu().tolist()


def update(x, h, a, k1, k2):
    if a == .5:
        return x + h*k2
    return x + h*(k1 + (k2 - k1)/(2*a))


def stage_candidates(field, x, t, h, a, k1, previous, density):
    dt = a*h
    result = {"rk2": x + dt*k1}
    if previous is not None:
        x_prev, t_prev = previous
        previous_h = t - t_prev
        secant = (x - x_prev)/previous_h
        result["history_secant"] = x + dt*secant
        acceleration = 2*(k1 - secant)/previous_h
        result["history_curvature"] = x + dt*k1 + .5*dt*dt*acceleration
    result["reference_stage"] = reference(field, x, t, t + dt, density)
    return result


def local_panel(field, noise, grid, stages, density, metadata):
    """Each set of stage choices starts from the same ordinary RK2 state."""
    rows = []
    x, previous = noise, None
    for segment, (t, end, a) in enumerate(zip(grid[:-1], grid[1:], stages), start=1):
        h = end - t
        k1 = field(x, t)
        candidates = stage_candidates(field, x, t, h, a, k1, previous, density)
        oracle_stage = candidates["reference_stage"]
        stage_check = reference(field, x, t, t + a*h, density//2)
        endpoint = reference(field, x, t, end, density)
        endpoint_check = reference(field, x, t, end, density//2)
        values = {}
        for method, point in candidates.items():
            values[method] = update(x, h, a, k1, field(point, t + a*h))
            errors = zip(rms(point - oracle_stage), rms(values[method] - endpoint),
                         rms(oracle_stage - stage_check), rms(endpoint - endpoint_check))
            for i, (stage, end_error, stage_delta, end_delta) in enumerate(errors):
                rows.append(dict(metadata, sample=i, segment=segment, start=t, end=end, a=a, method=method,
                                 stage_rms=stage, endpoint_rms=end_error, stage_ref_delta=stage_delta,
                                 endpoint_ref_delta=end_delta))
        previous, x = (x, t), values["rk2"]
    return rows


def sample(field, noise, grid, stages, method, density):
    x, previous, nfe, reference_nfe = noise, None, 0, 0
    for t, end, a in zip(grid[:-1], grid[1:], stages):
        h = end - t
        dt = a*h
        if previous is not None and method == "history_skip_midpoint" and a == .5:
            x_prev, t_prev = previous
            point = x + dt*(x - x_prev)/(t - t_prev)
            k1 = None
        else:
            k1 = field(x, t)
            nfe += 1
            point = x + dt*k1
            if method == "reference_stage":
                point = reference(field, x, t, t + dt, density)
                reference_nfe += 4*max(1, math.ceil(dt*density))
            elif previous is not None and method in ("history_secant", "history_curvature"):
                x_prev, t_prev = previous
                previous_h = t - t_prev
                secant = (x - x_prev)/previous_h
                if method == "history_secant":
                    point = x + dt*secant
                else:
                    point = point + dt*dt*(k1 - secant)/previous_h
        k2 = field(point, t + dt)
        nfe += 1
        previous, x = (x, t), update(x, h, a, k1, k2)
    return x, nfe, reference_nfe


def write_csv(path, rows):
    compressed = path.suffix == ".gz"
    open_csv = gzip.open if compressed else open
    with open_csv(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\r\n" if compressed else "\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(local, full):
    results = []
    for scope, rows in (("local", local), ("full", full)):
        groups = {}
        for row in rows:
            key = (row["field"], row.get("segment", 0), row["method"], row.get("nfe", 2))
            groups.setdefault(key, []).append(row)
        for (field, segment, method, nfe), group in groups.items():
            baseline = {(r["route"], r["seed"], r["sample"]): r
                        for r in groups[(field, segment, "rk2", 2 if scope == "local" else 6)]}
            errors = [r["endpoint_rms"] for r in group]
            paired = [r["endpoint_rms"] - baseline[(r["route"], r["seed"], r["sample"])]["endpoint_rms"] for r in group]
            results.append(dict(scope=scope, field=field, segment=segment, method=method, nfe=nfe,
                                rows=len(group), mean_rms=statistics.fmean(errors),
                                median_rms=statistics.median(errors), median_delta=statistics.median(paired),
                                lower_error_fraction=sum(delta < 0 for delta in paired)/len(paired)))
    return results


@torch.inference_mode()
def main():
    args = parse_args()
    if args.samples < 1 or args.reference_steps < 4 or args.reference_steps % 2 or args.max_routes < 1:
        raise ValueError("Use positive samples and route count, and an even reference density of at least four")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    router = archive_json("fm-midpoint-router-results.zip", "config.json")
    routes = router["routes"][:args.max_routes]
    fields, digest = synthetic_fields(), None
    if args.checkpoint_dir is not None:
        field, digest = load_field(args.checkpoint_dir, device)
        fields = {"otcfm": field}
    config = dict(fields=list(fields), checkpoint_sha256=digest, device=str(device), torch=str(torch.__version__),
                  dtype="float32" if digest else "float64", samples_per_seed=args.samples, seeds=args.seeds,
                  t1=router["t1"], routes=routes, reference_steps_per_unit=[args.reference_steps//2, args.reference_steps])
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")

    methods = ("rk2", "history_secant", "history_curvature", "reference_stage", "history_skip_midpoint")
    local, full = [], []
    start = time.perf_counter()
    for (name, field), seed in itertools.product(fields.items(), args.seeds):
        shape = (args.samples, 3072 if digest else 2)
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed),
                            dtype=torch.float32 if digest else torch.float64).to(device)
        if name == "cancellation":
            noise = .5 + .25*noise
        ref = reference(field, noise, 0., 1., args.reference_steps)
        convergence = rms(ref - reference(field, noise, 0., 1., args.reference_steps//2))
        for route, (u, a, b) in enumerate(routes):
            metadata = dict(field=name, seed=seed, route=route)
            grid, stages = (0., router["t1"], u, 1.), (.5, a, b)
            local.extend(local_panel(field, noise, grid, stages, args.reference_steps, metadata))
            for method in methods:
                if method == "history_skip_midpoint" and .5 not in stages[1:]:
                    continue
                output, nfe, reference_nfe = sample(field, noise, grid, stages, method, args.reference_steps)
                for index, error in enumerate(rms(output - ref)):
                    full.append(dict(metadata, sample=index, method=method, nfe=nfe, reference_stage_nfe=reference_nfe,
                                     endpoint_rms=error, endpoint_ref_delta=convergence[index]))
        print(f"{name}, seed {seed}: {len(routes)} routes completed in {time.perf_counter() - start:.1f}s total", flush=True)
    write_csv(args.out / "local.csv.gz", local)
    write_csv(args.out / "full.csv.gz", full)
    write_csv(args.out / "summary.csv", summary(local, full))


if __name__ == "__main__":
    main()
