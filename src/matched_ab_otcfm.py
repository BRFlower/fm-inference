"""Screen and confirm six-query RK2 and Adams–Bashforth policies on OT-CFM."""

import argparse
from pathlib import Path
import time
import zipfile
import json

import numpy as np
import torch

from followup import atomic_json, freeze, load_baseline, log, read_json, rig
from matched_ab import finish, prepare_prefix, query_times
from matched_ab_actions import prefix_signals, sample_actions
from midpoint_adaptive import benchmark
from midpoint_router import SIGNALS, route_indices
from midpoint_search import smoke_run
from quality import sha
from stage_point_study import reference, write_csv
from study import sync


TRAIN_SEED, SELECT_SEED, TIMING_SEED = 202751, 202752, 202755
TEST_SEEDS = (202753, 202754)
METHODS = ("rk2", "ab3", "ab2")


def score(features, metric):
    """Use the equivalent sample-space covariance product on small panels."""
    if len(features) >= features.shape[1]:
        return float(metric(features))
    x = np.asarray(features, dtype=np.float64)
    mean = x.mean(axis=0)
    centered = (x - mean)/np.sqrt(len(x) - 1)
    product = centered@metric.sqrt
    gram = product@product.T
    cross = np.sqrt(np.maximum(np.linalg.eigvalsh(gram), 0.)).sum()
    return float(max(0., np.square(mean - metric.mu).sum() + np.square(centered).sum() + metric.trace - 2*cross))


def featurize(feature, y):
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite velocity integration result")
    pixels = (y.reshape(-1, 3, 32, 32)*127.5 + 128).clamp(0, 255).to(torch.uint8)
    values = feature(pixels).float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite FID features")
    return values


def noise_batches(samples, batch, seed, device):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    for offset in range(0, samples, batch):
        yield offset, torch.randn((min(batch, samples - offset), 3072), generator=rng).to(device)


@torch.inference_mode()
def collect_panel(directory, field, feature, actions, t1, samples, seed, cfg, protocol, device):
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory/"progress.json"
    state = read_json(state_path) if state_path.exists() else {"complete": 0, "seconds": 0.}
    batch, chunk = cfg["fid_batch"], cfg["chunk"]
    feature_path, signal_path = directory/"features.npy", directory/"signals.npy"
    f_shape = (len(actions), samples, protocol["feature_dim"])
    s_shape = (samples, len(SIGNALS))
    if not state["complete"]:
        features = np.lib.format.open_memmap(feature_path, mode="w+", dtype="float32", shape=f_shape)
        signals = np.lib.format.open_memmap(signal_path, mode="w+", dtype="float32", shape=s_shape)
    else:
        features = np.load(feature_path, mmap_mode="r+")
        signals = np.load(signal_path, mmap_mode="r+")
        if features.shape != f_shape or signals.shape != s_shape or not 0 < state["complete"] <= samples:
            raise ValueError(f"Invalid cached panel in {directory}")
    for offset, x in noise_batches(samples, batch, seed, device):
        if offset < state["complete"]:
            continue
        start = time.perf_counter()
        prefix = prepare_prefix(field, x, t1, chunk)
        end = offset + len(x)
        signals[offset:end] = prefix_signals(prefix, t1).cpu().numpy()
        for i, action in enumerate(actions):
            y = finish(field, prefix, t1, action["route"], action["method"], chunk)
            features[i, offset:end] = featurize(feature, y)
            if offset == 0 and ((i + 1) % 9 == 0 or i + 1 == len(actions)):
                log(f"{directory.name}: first batch, {i + 1}/{len(actions)} actions")
        features.flush()
        signals.flush()
        state = dict(seed=seed, complete=end, network_evaluations=end*(3 + 3*len(actions)),
                     seconds=state["seconds"] + time.perf_counter() - start)
        atomic_json(state_path, state)
        log(f"{directory.name}: {end}/{samples} noises through {len(actions)} actions")
    return features, signals


def refine(actions, scores, count, t1):
    """Allocate the same number of one-coordinate neighbors to RK2 and AB3."""
    new = []
    steps = ((.03, .075, .05), (.015, .0375, .025), (.06, .15, .10))
    bounds = ((max(.55, t1 + .03), .96), (.35, .9), (.55, .95))
    for method in METHODS[:2]:
        ranked = sorted((i for i, action in enumerate(actions) if action["method"] == method), key=scores.__getitem__)
        seen = {tuple(actions[i]["route"]) for i in ranked}
        family = []
        for step in steps:
            for i in ranked:
                for axis, delta in enumerate(step):
                    for sign in (-1, 1):
                        route = list(actions[i]["route"])
                        route[axis] = round(route[axis] + sign*delta, 6)
                        if bounds[axis][0] <= route[axis] <= bounds[axis][1] and tuple(route) not in seen:
                            seen.add(tuple(route))
                            family.append(dict(method=method, route=route))
        if len(family) < count:
            raise ValueError(f"Only {len(family)} distinct refinement candidates for {method}")
        new.extend(family[:count])
    return new


def joined_features(path, main, extra):
    shape = (len(main) + len(extra), *main.shape[1:])
    out = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=shape)
    out[:len(main)] = main
    out[len(main):] = extra
    out.flush()
    return out


def score_panel(features, metric, label):
    result = []
    for i, panel in enumerate(features, 1):
        result.append(score(panel, metric))
        if i % 9 == 0 or i == len(features):
            log(f"{label}: scored {i}/{len(features)} actions")
    return result


def screen(output, field, feature, metric, protocol, initial, t1, args, cfg, device, stop):
    train, train_signals = collect_panel(output/"train", field, feature, initial, t1, args.panel_n,
                                        TRAIN_SEED, cfg, protocol, device)
    coarse_path = output/"original_grid.json"
    coarse = read_json(coarse_path) if coarse_path.exists() else score_panel(train, metric, "original grid")
    atomic_json(coarse_path, coarse)
    write_csv(output/"original_grid.csv", [
        dict(action=i, method=a["method"], u=a["route"][0], a=a["route"][1], b=a["route"][2], score=s)
        for i, (a, s) in enumerate(zip(initial, coarse))
    ])
    if stop:
        return None

    selection_path = output/"selection.json"
    if selection_path.exists():
        return read_json(selection_path)
    from matched_ab_calibration import calibrate

    selected, selected_signals = collect_panel(output/"select", field, feature, initial, t1, args.panel_n,
                                              SELECT_SEED, cfg, protocol, device)
    extra = refine(initial, coarse, args.refine_per_family, t1) if args.refine_per_family else []
    if extra:
        freeze(output/"refinement.json", extra)
        train_more, _ = collect_panel(output/"train_refined", field, feature, extra, t1, args.panel_n,
                                      TRAIN_SEED, cfg, protocol, device)
        select_more, _ = collect_panel(output/"select_refined", field, feature, extra, t1, args.panel_n,
                                       SELECT_SEED, cfg, protocol, device)
        train = joined_features(output/"train_with_refinement.npy", train, train_more)
        selected = joined_features(output/"select_with_refinement.npy", selected, select_more)
    actions = initial + extra
    selection = calibrate(train, train_signals, selected, selected_signals, metric, actions,
                          cfg["fid_batch"], device, args.shortlist)
    result = dict(actions=actions, **selection)
    atomic_json(selection_path, result)
    return result


@torch.inference_mode()
def evaluate(path, policy, actions, field, feature, metric, cfg, t1, samples, seed, device):
    if path.exists():
        return read_json(path)
    counter = torch.zeros(len(actions), dtype=torch.long)
    features, latency = [], []
    batch, chunk = cfg["fid_batch"], cfg["chunk"]
    chooser = lambda signals: route_indices(policy, signals)
    warm = torch.zeros((min(batch, samples), 3072), device=device)
    sample_actions(field, warm, t1, actions, chooser, chunk)
    for offset, x in noise_batches(samples, batch, seed, device):
        sync(device)
        start = time.perf_counter()
        y, indices = sample_actions(field, x, t1, actions, chooser, chunk)
        sync(device)
        latency.append(time.perf_counter() - start)
        counter += torch.bincount(indices.cpu(), minlength=len(actions))
        features.append(featurize(feature, y))
        if offset == 0 or (offset//batch + 1) % 64 == 0 or offset + len(x) == samples:
            log(f"{path.stem}: {offset + len(x)}/{samples} held-out images")
    result = dict(score=score(np.concatenate(features), metric), samples=samples, seed=seed, nfe=6,
                  action_counts=counter.tolist(), generation_ms_per_image=1000*sum(latency)/samples,
                  batch_p95_ms=1000*float(np.quantile(latency, .95)), generation_batch_seconds=latency)
    atomic_json(path, result)
    return result


@torch.inference_mode()
def compare_numerics(output, selection, field, cfg, t1, args, device):
    rows = []
    for seed in TEST_SEEDS:
        for offset, x in noise_batches(args.numeric_n, cfg["fid_batch"], seed, device):
            exact = reference(field, x, 0., 1., args.reference_steps)
            coarse = reference(field, x, 0., 1., args.reference_steps//2)
            error_floor = (coarse - exact).square().mean(1).sqrt().cpu().tolist()
            for name, policy in selection["policies"].items():
                y, actions = sample_actions(field, x, t1, selection["actions"],
                                            lambda s: route_indices(policy, s), cfg["chunk"])
                errors = (y - exact).square().mean(1).sqrt().cpu().tolist()
                rows.extend(dict(policy=name, seed=seed, sample=offset + i, action=int(action),
                                 endpoint_rms=err, ref_rms_shift=floor)
                            for i, (action, err, floor) in enumerate(zip(actions, errors, error_floor)))
    write_csv(output/"numeric_paired.csv.gz", rows)


def compare_latency(output, selection, field, cfg, t1, blocks, device):
    raw_path, summary_path = output/"timing_raw.csv", output/"timing_summary.csv"
    if raw_path.exists() and summary_path.exists():
        return
    raw, summaries = [], []
    policies = selection["policies"]

    def sampler(field, x, policy, chunk):
        return sample_actions(field, x, t1, selection["actions"], lambda s: route_indices(policy, s), chunk)[0]

    for left, right in (("fixed_ab3", "fixed_rk2"), ("router_ab3", "router_rk2"),
                        ("router_pooled", "fixed_overall"), ("router_pooled", "mixture_pooled")):
        label = f"{left}_vs_{right}"
        pairs, stats = benchmark(label, policies[left], policies[right], field, device, cfg, blocks,
                                 sampler=sampler, seed=TIMING_SEED)
        raw.extend(pairs)
        summaries.append(stats)
        log(f"{label}: completed {blocks} timing blocks")
    write_csv(raw_path, raw)
    write_csv(summary_path, summaries)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("screen", "calibrate", "confirm", "run", "smoke"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--baseline", type=Path, default=Path("results/fm-v4-results.zip"))
    p.add_argument("--router", type=Path, default=Path("results/fm-midpoint-router-results.zip"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("fm-checkpoints"))
    p.add_argument("--fid-cache", type=Path, default=Path("fm-checkpoints/fid"))
    p.add_argument("--cifar-root", type=Path, default=Path("fm-checkpoints/cifar10"))
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--device")
    p.add_argument("--panel-n", type=int)
    p.add_argument("--confirm-n", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--chunk", type=int)
    p.add_argument("--threads", type=int)
    p.add_argument("--refine-per-family", type=int)
    p.add_argument("--shortlist", type=int, default=5)
    p.add_argument("--numeric-n", type=int)
    p.add_argument("--timing-blocks", type=int)
    p.add_argument("--reference-steps", type=int, default=64)
    args = p.parse_args()
    smoke = args.stage == "smoke"
    for key, default in dict(panel_n=24 if smoke else 4096, confirm_n=24 if smoke else 50000,
                             refine_per_family=2 if smoke else 6, numeric_n=2 if smoke else 64,
                             timing_blocks=2 if smoke else 20).items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if min(args.panel_n, args.confirm_n) < 2 or args.shortlist < 2:
        p.error("Use at least two samples per FID panel and two shortlist actions")
    if min(args.refine_per_family, args.numeric_n, args.timing_blocks) < 0 or args.reference_steps < 4 or args.reference_steps % 2:
        p.error("Use nonnegative diagnostic sizes and an even reference density of at least four")
    for key in ("batch", "chunk", "threads"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            p.error(f"--{key} must be positive")
    return args


def main():
    args = arguments()
    smoke = args.stage == "smoke"
    device = torch.device(args.device or ("cpu" if smoke else "cuda"))
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError(f"Unavailable device {device}. Use --device cpu for a small formal pilot.")
    if smoke:
        cfg, protocol, checkpoint, _, sources = smoke_run()
    else:
        cfg, protocol, checkpoint, _, _ = load_baseline(args.baseline)
        sources = dict(v4_sha256=sha(args.baseline), router_sha256=sha(args.router))
    with zipfile.ZipFile(args.router) as archive:
        router = json.loads(archive.read("config.json"))
    if not smoke and (router["sources"]["v4_sha256"] != sources["v4_sha256"]
                      or router["checkpoint"] != checkpoint or router["fid_protocol"] != protocol):
        raise ValueError("The route table and v4 archive need the same model and FID protocol")
    for override, key in (("batch", "fid_batch"), ("chunk", "chunk"), ("threads", "cpu_threads")):
        value = getattr(args, override)
        if value is not None:
            cfg[key] = value
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    t1 = router["t1"]
    initial = [dict(method=method, route=route) for method in METHODS for route in router["routes"]]
    for action in initial:
        query_times(t1, action["route"])
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    freeze(output/"config.json", dict(version="matched-ab-otcfm-v1", smoke=smoke, sources=sources,
           checkpoint=checkpoint, fid_protocol=protocol, device=str(device), torch=str(torch.__version__),
           batch=cfg["fid_batch"], chunk=cfg["chunk"], threads=cfg["cpu_threads"], t1=t1, actions=initial,
           train_seed=TRAIN_SEED, selection_seed=SELECT_SEED, test_seeds=list(TEST_SEEDS), timing_seed=TIMING_SEED,
           panel_n=args.panel_n, confirm_n=args.confirm_n, refine_per_family=args.refine_per_family,
           shortlist=args.shortlist, numeric_n=args.numeric_n, reference_steps=args.reference_steps,
           timing_blocks=args.timing_blocks))
    selection = output/"selection.json"
    if args.stage == "confirm" and not selection.exists():
        raise FileNotFoundError("Run calibrate first with the same settings and output directory")
    log(f"Loading {protocol['metric']} backend on {device}")
    field, feature, metric = rig(cfg, protocol, checkpoint, args, device)
    if args.stage != "confirm":
        fitted = screen(output, field, feature, metric, protocol, initial, t1, args, cfg, device, args.stage == "screen")
    else:
        fitted = read_json(selection)
    if args.stage in ("run", "confirm", "smoke"):
        directory = output/"confirmation"
        directory.mkdir(exist_ok=True)
        rows = []
        for seed in TEST_SEEDS:
            results = {}
            for name, policy in fitted["policies"].items():
                result = evaluate(directory/f"{name}-{seed}.json", policy, fitted["actions"], field,
                                  feature, metric, cfg, t1, args.confirm_n, seed, device)
                results[name] = result
                rows.append(dict(policy=name, metric=protocol["metric"], **{
                    k: v for k, v in result.items() if k != "generation_batch_seconds"}))
            if "router_pooled_shuffle" in results and (results["router_pooled"]["action_counts"]
                                                      != results["router_pooled_shuffle"]["action_counts"]):
                raise ValueError("The shuffled comparison must preserve the joint action histogram")
        write_csv(output/"confirmation.csv", rows)
        if args.numeric_n and not (output/"numeric_paired.csv.gz").exists():
            compare_numerics(output, fitted, field, cfg, t1, args, device)
        if args.timing_blocks:
            compare_latency(output, fitted, field, cfg, t1, args.timing_blocks, device)


if __name__ == "__main__":
    main()
