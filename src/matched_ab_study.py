"""Paired RK2 and Adams–Bashforth comparison using the project's 18 query schedules."""

import argparse
import json
import time
from pathlib import Path

import torch

from matched_ab import METHODS, finish, prepare_prefix
from stage_point_study import archive_json, load_field, reference, synthetic_fields, write_csv


SIGNALS = ("acceleration_growth", "acceleration_turn", "relative_velocity_change", "endpoint_drift",
           "state_rms", "velocity_rms", "endpoint_rms", "state_velocity_cosine")
RIDGE = (.001, .01, .1, 1., 10.)
HISTORICAL_ROUTE = [.88, .5, .825]


def rms(x):
    return x.square().mean(dim=-1).sqrt()


def cosine(x, y):
    return (x*y).mean(dim=-1)/(rms(x)*rms(y)).clamp_min(1e-12)


def signals(prefix, t1):
    left, right = prefix.k_mid - prefix.k0, prefix.k1 - prefix.k_mid
    n_left, n_right = rms(left), rms(right)
    endpoint = prefix.x1 + (1 - t1)*prefix.k1
    prior_endpoint = prefix.midpoint + (1 - t1/2)*prefix.k_mid
    return torch.stack((
        (n_right - n_left)/(n_right + n_left).clamp_min(1e-12),
        1 - cosine(left, right).clamp(-1, 1),
        n_right/(rms(prefix.k1) + rms(prefix.k_mid)).clamp_min(1e-12),
        rms(endpoint - prior_endpoint)/(rms(endpoint) + rms(prior_endpoint)).clamp_min(1e-12),
        rms(prefix.x1), rms(prefix.k1), rms(endpoint), cosine(prefix.x1, prefix.k1),
    ), dim=1)


def panel(field, noise, t1, routes, density, batch):
    feature_batches, loss_batches, boundary_batches, ref_deltas = [], [], [], []
    boundaries = sorted({route[0] for route in routes})
    for x in noise.split(batch):
        fine, coarse, previous_t = x, x, 0.
        refs, ref_shifts = {}, []
        for t in [*boundaries, 1.]:
            fine = reference(field, fine, previous_t, t, density)
            coarse = reference(field, coarse, previous_t, t, density//2)
            refs[t] = fine
            ref_shifts.append(rms(fine - coarse))
            previous_t = t
        ref_deltas.append(torch.stack(ref_shifts, dim=1).amax(dim=1).cpu())
        prefix = prepare_prefix(field, x, t1, batch)
        feature_batches.append(signals(prefix, t1).cpu().double())
        terminal_by_method, boundary_by_method = [], []
        for method in METHODS:
            terminal, boundary = [], []
            for route in routes:
                endpoint, x_u = finish(field, prefix, t1, route, method, batch, return_boundary=True)
                terminal.append(rms(endpoint - refs[1.]))
                boundary.append(rms(x_u - refs[route[0]]))
            terminal_by_method.append(torch.stack(terminal, dim=1))
            boundary_by_method.append(torch.stack(boundary, dim=1))
        loss_batches.append(torch.stack(terminal_by_method).cpu().double())
        boundary_batches.append(torch.stack(boundary_by_method).cpu().double())
    features = torch.cat(feature_batches)
    losses = torch.cat(loss_batches, dim=1)
    boundary = torch.cat(boundary_batches, dim=1)
    ref_delta = torch.cat(ref_deltas)
    if not all(torch.isfinite(value).all() for value in (features, losses, boundary, ref_delta)):
        raise ValueError("Non-finite feature, trajectory error, or reference difference")
    return features, losses, boundary, ref_delta


def routed_loss(losses, choices):
    return losses.gather(1, choices[:, None]).flatten()


def predict(features, model):
    normalized = ((features - model["mean"])/model["std"]).clamp(-4, 4)
    return (normalized@model["weights"] + model["bias"]).argmin(dim=1)


def select_policies(train, validation):
    train_x, train_y = train
    val_x, val_y = validation
    mean, std = train_x.mean(dim=0), train_x.std(dim=0, unbiased=False).clamp_min(1e-8)
    normalized = ((train_x - mean)/std).clamp(-4, 4)
    centered = normalized - normalized.mean(dim=0)
    gram = centered.T@centered/len(centered)
    identity = torch.eye(len(mean), dtype=gram.dtype)
    result = {}
    for method, target, heldout in zip(METHODS, train_y, val_y):
        fixed = int(heldout.mean(dim=0).argmin())
        # Center each row to fit route differences without fitting overall sample difficulty.
        target = target - target.mean(dim=1, keepdim=True)
        rhs = centered.T@target/len(centered)
        models = []
        for ridge in RIDGE:
            weights = torch.linalg.solve(gram + ridge*identity, rhs)
            bias = target.mean(dim=0) - normalized.mean(dim=0)@weights
            model = dict(mean=mean, std=std, weights=weights, bias=bias, ridge=ridge)
            val_loss = float(routed_loss(heldout, predict(val_x, model)).mean())
            models.append(dict(model, validation_rms=val_loss))
        winner = min(models, key=lambda model: model["validation_rms"])
        result[method] = dict(fixed=fixed, validation_fixed_rms=float(heldout[:, fixed].mean()),
                              router=winner, validation_by_ridge={str(m["ridge"]): m["validation_rms"] for m in models})
    return result


def metrics(errors, baseline):
    difference = errors - baseline
    return dict(mean_rms=float(errors.mean()), median_rms=float(errors.quantile(.5)),
                p90_rms=float(errors.quantile(.9)), mean_delta_vs_rk2=float(difference.mean()),
                lower_error_fraction=float((difference < 0).double().mean()))


def choices_for(field, seed, selected, features, losses, historical):
    count = len(features)
    rk2 = selected["rk2"]
    rk2_routed = predict(features, rk2["router"])
    fixed_rk2 = torch.full((count,), rk2["fixed"], dtype=torch.long)
    history = torch.full((count,), historical, dtype=torch.long)
    shuffled_order = torch.randperm(count, generator=torch.Generator().manual_seed(seed + 1_000_000))
    policy_rows, raw_rows = [], []
    for index, method in enumerate(METHODS):
        policy = selected[method]
        routed = predict(features, policy["router"])
        choices = dict(historical=history, matched_rk2_fixed=fixed_rk2, matched_rk2_router=rk2_routed,
                       tuned_fixed=torch.full((count,), policy["fixed"], dtype=torch.long), tuned_router=routed,
                       shuffled_router=routed[shuffled_order], oracle=losses[index].argmin(dim=1))
        for name, chosen in choices.items():
            value = routed_loss(losses[index], chosen)
            rk2_baseline = losses[0][:, rk2["fixed"]]
            # Shared routes isolate the integrator, while optimized policies use tuned fixed RK2 as comparator.
            if name in ("historical", "matched_rk2_fixed", "matched_rk2_router"):
                rk2_baseline = routed_loss(losses[0], chosen)
            policy_rows.append(dict(field=field, seed=seed, method=method, policy=name, nfe=6, count=count,
                                    **metrics(value, rk2_baseline),
                                    mean_delta_vs_own_fixed=float((value - losses[index][:, policy["fixed"]]).mean()),
                                    route_counts=json.dumps(torch.bincount(chosen, minlength=losses.shape[-1]).tolist())))
            raw_rows.extend(dict(field=field, seed=seed, sample=i, method=method, policy=name, route=route,
                                 endpoint_rms=error) for i, (route, error) in enumerate(zip(chosen.tolist(), value.tolist())))
    return policy_rows, raw_rows


def save_json(path, value):
    def encode(item):
        if isinstance(item, torch.Tensor):
            return item.tolist()
        raise TypeError(f"Unsupported result type {type(item)}")

    path.write_text(json.dumps(value, indent=2, default=encode) + "\n", encoding="utf-8", newline="\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=512, help="Number of independent initial noises per seed")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--reference-steps", type=int, default=96)
    parser.add_argument("--seeds", type=int, nargs="+", default=[202721, 202722, 202723, 202724, 202725],
                        help="Train seed, selection seed, then one or more independent test seeds")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.samples < 2 or args.batch < 1 or args.threads < 1:
        parser.error("Use at least two samples and positive batch and thread counts")
    if args.reference_steps < 4 or args.reference_steps % 2:
        parser.error("Use an even reference step count of at least four")
    if len(args.seeds) < 3 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds for training, selection, and testing")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    config = archive_json("fm-midpoint-router-results.zip", "config.json")
    routes, t1 = config["routes"], config["t1"]
    historical = routes.index(HISTORICAL_ROUTE)
    fields, digest, dim, dtype = synthetic_fields(), None, 2, torch.float64
    if args.checkpoint_dir is not None:
        field, digest = load_field(args.checkpoint_dir, device)
        fields, dim, dtype = {"otcfm": field}, 3072, torch.float32
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out/"config.json", dict(fields=list(fields), t1=t1, routes=routes, methods=METHODS,
              samples_per_seed=args.samples, batch=args.batch, threads=args.threads, device=str(device),
              torch=str(torch.__version__), dtype=str(dtype), checkpoint_sha256=digest,
              train_seed=args.seeds[0], validation_seed=args.seeds[1], test_seeds=args.seeds[2:],
              reference_steps=[args.reference_steps//2, args.reference_steps], historical_route=historical,
              signals=SIGNALS, ridge_candidates=RIDGE, selected_policy_nfe=6,
              offline_candidate_nfe=3 + len(routes)*len(METHODS)*3))

    started = time.perf_counter()
    selections, route_rows, raw_rows, signal_rows, policies, assignments = {}, [], [], [], [], []
    for name, field in fields.items():
        for i, seed in enumerate(args.seeds):
            split = ("train", "validation")[i] if i < 2 else "test"
            x = torch.randn((args.samples, dim), generator=torch.Generator().manual_seed(seed), dtype=dtype)
            if name == "cancellation":
                x = .5 + .25*x
            features, losses, boundary, shifts = panel(field, x.to(device), t1, routes, args.reference_steps, args.batch)
            if i == 0:
                training = (features, losses)
            elif i == 1:
                selections[name] = select_policies(training, (features, losses))
            else:
                scores, choices = choices_for(name, seed, selections[name], features, losses, historical)
                policies.extend(scores)
                assignments.extend(choices)
            for method_idx, method in enumerate(METHODS):
                for route in range(len(routes)):
                    paired = losses[method_idx, :, route]
                    boundary_rms = boundary[method_idx, :, route]
                    route_rows.append(dict(field=name, split=split, seed=seed, method=method, route=route, nfe=6,
                                           **metrics(paired, losses[0, :, route]), mean_boundary_rms=float(boundary_rms.mean())))
                    raw_rows.extend(dict(field=name, split=split, seed=seed, sample=j, method=method,
                                         route=route, endpoint_rms=error, boundary_rms=at_u)
                                    for j, (error, at_u) in enumerate(zip(paired.tolist(), boundary_rms.tolist())))
            signal_rows.extend(dict(field=name, split=split, seed=seed, sample=j, ref_rms_shift=float(shifts[j]),
                                    **dict(zip(SIGNALS, feature))) for j, feature in enumerate(features.tolist()))
            print(f"{name} {split} seed {seed}: {len(routes)} matched routes ({time.perf_counter()-started:.1f}s elapsed)",
                  flush=True)
    write_csv(args.out/"route_metrics.csv", route_rows)
    write_csv(args.out/"policy_metrics.csv", policies)
    write_csv(args.out/"paired_losses.csv.gz", raw_rows)
    write_csv(args.out/"prefix_signals.csv.gz", signal_rows)
    write_csv(args.out/"policy_assignments.csv.gz", assignments)
    save_json(args.out/"selection.json", selections)


if __name__ == "__main__":
    main()
