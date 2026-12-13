"""Resume the full RK2 panel or compare RK3 controls on the saved paired noise."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from followup import atomic_json, freeze, load_baseline, log, read_json, rig
from matched_ab_comparison import NOISE_SEED, open_array
from matched_ab_otcfm import featurize, noise_batches, score
from midpoint_frontier import sample_fixed, static_method
from quality import sha
from stage_point_study import archive_json, reference, write_csv


BASELINE = Path("results/fm-v4-results.zip")
FRONTIER = "fm-midpoint-frontier-results.zip"
ARCHIVED_PANEL = Path("experiments/matched-ab/otcfm-comparison")


def methods_for(suite):
    if suite == "rk2-50k":
        panel = read_json(ARCHIVED_PANEL/"config.json")
        u, a, b = panel["rk_route"]
        return [static_method("RK2-6 route 1", [0., panel["t1"], u, 1.], [2, 2, 2], [.5, a, b])]
    entries = archive_json(FRONTIER, "fixed_6_search/selection.json")["low_rows"]
    rk3 = min((r for r in entries if r["method"]["orders"] == [3, 3]), key=lambda r:r["fid"])
    five = archive_json(FRONTIER, "winners.json")["5"]
    five_screen = archive_json(FRONTIER, "fixed_5_search/selection.json")["low_rows"]
    two_rk2 = min((r for r in five_screen if sorted(r["method"]["orders"]) == [1, 2, 2]),
                  key=lambda r:r["fid"])
    return [
        dict(rk3["method"], name="RK3-6"),
        dict(five, name="RK3+RK2-5"),
        dict(two_rk2["method"], name="RK2+Euler+RK2-5"),
    ]


def seed_features(source, features, metadata):
    prior = read_json(source/"config.json")
    known = read_json(ARCHIVED_PANEL/"config.json")
    if prior != known:
        raise ValueError("Prior feature cache does not match the archived paired evaluation")
    if (metadata["noise_seed"], metadata["batch"], metadata["threads"], metadata["device"], metadata["torch"]) != (
            prior["noise_seed"], prior["batch"], prior["threads"], prior["device"], prior["torch"]):
        raise ValueError("Prior feature cache requires the same noise seed, batch, threads, device and PyTorch")
    progress = read_json(source/"image_progress.json")
    if progress["complete"] != prior["samples"] or prior["samples"] > features.shape[1]:
        raise ValueError("Prior panel is incomplete or longer than the requested run")
    existing = np.load(source/"features.npy", mmap_mode="r")
    if existing.shape != (len(prior["methods"]), prior["samples"], features.shape[-1]):
        raise ValueError("Unexpected cached feature shape")
    features[0, :prior["samples"]] = existing[prior["methods"].index("RK2-6")]
    features.flush()
    return prior["samples"]


def report_fid(path, features, methods, metric, size, halves=False):
    panels = [("all", features[:, :size])]
    if halves:
        panels.extend((("first_half", features[:, :size//2]), ("second_half", features[:, size//2:size])))
    write_csv(path, [dict(panel=label, method=method["name"], nfe=method["nfe"],
                          samples=data.shape[1], fid=score(values, metric))
                     for label, data in panels for method, values in zip(methods, data)])


def generate(out, field, feature, metric, methods, args, device, metadata):
    state_path = out/"progress.json"
    state = read_json(state_path) if state_path.exists() else dict(complete=0, seconds=0., reused_samples=0)
    num, batch = args.samples, args.batch
    features = open_array(out/"features.npy", (len(methods), num, 2048), "float32", state["complete"])
    states = None
    if args.rms_samples:
        states = open_array(out/"endpoints.npy", (len(methods), args.rms_samples, 3072), "float32", state["complete"])
    if args.prior and not state["complete"]:
        reused = seed_features(args.prior, features, metadata)
        state = dict(complete=reused, seconds=0., reused_samples=reused)
        atomic_json(state_path, state)
        log(f"Reused {reused} paired RK2 features from the screenshot evaluation")
    through = args.through or num
    for offset, x in noise_batches(num, batch, NOISE_SEED, device):
        if offset < state["complete"]:
            continue
        if offset >= through:
            break
        started = time.perf_counter()
        end = offset + len(x)
        for i, method in enumerate(methods):
            y = sample_fixed(field, x, method, batch)
            features[i, offset:end] = featurize(feature, y)
            if states is not None and offset < args.rms_samples:
                n = min(end, args.rms_samples) - offset
                states[i, offset:offset+n] = y[:n].cpu().numpy()
        features.flush()
        if states is not None:
            states.flush()
        state = dict(state, complete=end, seconds=state["seconds"] + time.perf_counter() - started)
        atomic_json(state_path, state)
        if end == through or end == num or end % (64 if num <= 4096 else 128) == 0:
            log(f"FID generation {end}/{num}, {len(methods)} methods")
        if end in (512, 1024, 4096, 10000) and end < num:
            report_fid(out/f"fid_checkpoint_{end}.csv", features, methods, metric, end)
    if state["complete"] == num:
        report_fid(out/"fid.csv", features, methods, metric, num, halves=args.suite == "paired-controls")
    return state["complete"]


def measure_rms(out, field, methods, args, device):
    path = out/"rms.csv"
    if path.exists():
        with path.open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = []
    if len(rows) % len(methods):
        raise ValueError("Incomplete RMS checkpoint")
    endpoints = np.load(out/"endpoints.npy", mmap_mode="r")
    for offset, x in noise_batches(args.rms_samples, args.batch, NOISE_SEED, device):
        if offset < len(rows)//len(methods):
            continue
        end = offset + len(x)
        ref = reference(field, x, 0., 1., 32).cpu().numpy()
        joint = np.sqrt(np.square(endpoints[:, offset:end] - ref).mean(axis=-1))
        rows.extend(dict(sample=offset+j, method=method["name"], nfe=method["nfe"], rms=float(value))
                    for method, values in zip(methods, joint) for j, value in enumerate(values))
        tmp = path.with_suffix(".tmp")
        write_csv(tmp, rows)
        tmp.replace(path)
        log(f"RMS {end}/{args.rms_samples} paired RK4-32 references")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("rk2-50k", "paired-controls"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--rms-samples", type=int)
    p.add_argument("--through", type=int, help="Stop at this batch boundary and preserve the full-panel cache")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("fm-checkpoints"))
    p.add_argument("--fid-cache", type=Path, default=Path("fm-checkpoints/fid"))
    p.add_argument("--cifar-root", type=Path, default=Path("fm-checkpoints/cifar10"))
    p.add_argument("--no-download", action="store_true")
    args = p.parse_args()
    full = args.suite == "rk2-50k"
    args.samples = 50000 if full else 256
    if args.rms_samples is None:
        args.rms_samples = 0 if full else 16
    if (args.batch < 1 or args.threads < 1 or not 0 <= args.rms_samples <= args.samples
            or args.rms_samples % args.batch or (not full and args.batch != 8)
            or (args.through is not None and (not 0 < args.through <= args.samples or args.through % args.batch))
            or (args.prior is not None and (not full or args.rms_samples or args.batch != 8
                                           or args.through is not None and args.through < 256))):
        p.error("Use complete batches matching the selected noise and reference panel")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cfg, protocol, checkpoint, _, _ = load_baseline(BASELINE)
    cfg["fid_batch"] = cfg["chunk"] = args.batch
    methods = methods_for(args.suite)
    metadata = dict(version="matched-rk-followup-v1", suite=args.suite, methods=methods, samples=args.samples,
                    rms_samples=args.rms_samples, batch=args.batch, threads=args.threads, device=str(device),
                    torch=str(torch.__version__), noise_seed=NOISE_SEED, reference_steps=32,
                    checkpoint=checkpoint, protocol=protocol, baseline_sha256=sha(BASELINE))
    args.out.mkdir(parents=True, exist_ok=True)
    freeze(args.out/"config.json", metadata)
    field, feature, metric = rig(cfg, protocol, checkpoint, args, device)
    if generate(args.out, field, feature, metric, methods, args, device, metadata) == args.samples and args.rms_samples:
        measure_rms(args.out, field, methods, args, device)


if __name__ == "__main__":
    main()
