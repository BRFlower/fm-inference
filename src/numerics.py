"""ODE probes, held-out schedule evaluation and trajectory-level diagnostics."""
import numpy as np
import torch


def velocity(field, x, t, chunk):
    if len(x) <= chunk:
        return field(x, t)
    return torch.cat([field(part, t) for part in x.split(chunk)], dim=0)


def rk4(field, x, t, h, chunk):
    k1 = velocity(field, x, t, chunk)
    k2 = velocity(field, x + h / 2 * k1, t + h / 2, chunk)
    k3 = velocity(field, x + h / 2 * k2, t + h / 2, chunk)
    k4 = velocity(field, x + h * k3, t + h, chunk)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@torch.inference_mode()
def reference_path(field, x0, steps, chunk, save_path=True):
    x = x0
    path = [x]
    for i in range(steps):
        x = rk4(field, x, i / steps, 1 / steps, chunk)
        if save_path:
            path.append(x)
    return torch.stack(path) if save_path else x


def as_numpy(tensor):
    return tensor.detach().cpu().numpy()


@torch.inference_mode()
def probe(field, ref, coarse_steps, radius, chunk):
    """Replace one reference interval by one Euler update, then resume common RK4.

    Additionally inject exactly radius units in the *same defect direction* at
    that interval's endpoint. All variants start from the exact same reference
    state and use the exact same RK4 suffix and grid.
    """
    fine_steps = ref.shape[0] - 1
    n = ref.shape[1]
    if fine_steps % coarse_steps:
        raise ValueError("reference steps must be divisible by probe steps")
    stride = fine_steps // coarse_steps
    h = 1 / coarse_steps
    local, initial, valid = [], [], []
    for i in range(coarse_steps):
        start = i * stride
        end = start + stride
        coarse = ref[start] + h * velocity(field, ref[start], start / fine_steps, chunk)
        defect = coarse - ref[end]
        length = torch.linalg.vector_norm(defect, dim=-1)
        mask = length > 1e-7
        direction = defect / length.clamp_min(1e-7)[:, None]
        equal = ref[end] + radius * direction
        local.append(length)
        valid.append(mask)
        initial.append(torch.cat((coarse, equal), dim=0))

    # At each reference node append the probes beginning there. Vectorize all
    # active suffixes, avoiding one Python-level ODE loop per probe interval.
    active = initial[0]
    for i in range(stride, fine_steps):
        if i > stride and i % stride == 0:
            active = torch.cat((active, initial[i // stride - 1]), dim=0)
        active = rk4(field, active, i / fine_steps, 1 / fine_steps, chunk)
    active = torch.cat((active, initial[-1]), dim=0) if coarse_steps > 1 else active
    terminal_states = active.reshape(coarse_steps, 2, n, 2)
    distance = torch.linalg.vector_norm(terminal_states - ref[-1][None, None, :, :], dim=-1)
    local_np = as_numpy(torch.stack(local)).T
    valid_np = as_numpy(torch.stack(valid)).T
    terminal = as_numpy(distance[:, 0]).T
    equal_error = as_numpy(distance[:, 1]).T
    equal_error = np.where(valid_np, equal_error, np.nan)
    if not np.isfinite(local_np).all() or not np.isfinite(terminal).all():
        raise RuntimeError("Non-finite probe errors")
    return {"local": local_np, "terminal": terminal, "equal_error": equal_error,
            "time": (np.arange(coarse_steps) + 0.5) / coarse_steps,
            "h": h, "radius": radius}


def ranks(a):
    """Average ranks, including ties; use one-based index by convention."""
    order = np.argsort(a, kind="stable")
    sorted_a = a[order]
    _, first, count = np.unique(sorted_a, return_index=True, return_counts=True)
    avg = first + (count + 1) / 2
    result = np.empty(len(a), dtype=float)
    result[order] = np.repeat(avg, count)
    return result


def spearman(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def per_trajectory_stats(local, terminal):
    j, k = np.triu_indices(local.shape[1], 1)
    a = local[:, j] - local[:, k]
    b = terminal[:, j] - terminal[:, k]
    valid = (np.abs(a) > 1e-7) & (np.abs(b) > 1e-7)
    inversions = (a * b < 0) & valid
    n = valid.sum(axis=1)
    rates = np.divide(inversions.sum(axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
    correlations = np.array([spearman(x, y) for x, y in zip(local, terminal)])
    return correlations, rates


def bootstrap_mean(values, rng, reps):
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    picks = rng.integers(0, len(values), size=(reps, len(values)))
    means = values[picks].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(q) for q in np.quantile(means, [0.025, 0.975])],
            "n": len(values)}


def summarize_probe(probes, start, end, seed, reps):
    local = probes["local"][start:end]
    terminal = probes["terminal"][start:end]
    equal = probes["equal_error"][start:end] / probes["radius"]
    ratio = np.divide(terminal, local, out=np.full_like(local, np.nan), where=local > 1e-7)
    rho, reversal = per_trajectory_stats(local, terminal)
    local_mean, terminal_mean = local.mean(0), terminal.mean(0)
    rng = np.random.default_rng(seed)
    profile_rhos = []
    for _ in range(reps):
        ix = rng.integers(0, len(local), size=len(local))
        profile_rhos.append(spearman(local[ix].mean(0), terminal[ix].mean(0)))
    profile_rhos = np.asarray(profile_rhos)
    profile_rhos = profile_rhos[np.isfinite(profile_rhos)]
    top_local = int(local_mean.argmax())
    top_terminal = int(terminal_mean.argmax())
    return {
        "n": len(local),
        "profile_spearman": spearman(local_mean, terminal_mean),
        "profile_spearman_ci95": np.quantile(profile_rhos, [0.025, 0.975]).tolist() if len(profile_rhos) else [None, None],
        "trajectory_spearman": bootstrap_mean(rho, rng, reps),
        "ranking_reversal_rate": bootstrap_mean(reversal, rng, reps),
        "peak_local_time": float(probes["time"][top_local]),
        "peak_terminal_time": float(probes["time"][top_terminal]),
        "local_mean": local_mean.tolist(),
        "terminal_mean": terminal_mean.tolist(),
        "actual_amplification_median": np.nanmedian(ratio, axis=0).tolist(),
        "equal_norm_amplification_mean": np.nanmean(equal, axis=0).tolist(),
        "equal_norm_amplification_q25": np.nanquantile(equal, 0.25, axis=0).tolist(),
        "equal_norm_amplification_q75": np.nanquantile(equal, 0.75, axis=0).tolist(),
        "equal_norm_valid_fraction": np.isfinite(equal).mean(0).tolist(),
    }


def build_grid(profile, times, nfe):
    """Equal-mass discretization with density proportional to sqrt(error).

    For Euler, a weighted local error model c(t)*h^2 yields an approximate
    accumulated magnitude bound integral c(t)/rho(t) dt. Minimizing it at
    fixed integral rho gives rho proportional to sqrt(c). Use a small common
    floor so almost-zero estimated error does not create a huge interval.
    """
    fine = np.linspace(0, 1, 8193)
    profile = np.asarray(profile, dtype=np.float64)
    floor = max(0.02 * profile.max(), 1e-12)
    density = np.sqrt(np.maximum(np.interp(fine, times, profile), floor))
    cumulative = np.concatenate(([0.0], np.cumsum((density[:-1] + density[1:]) / 2)))
    grid = np.interp(np.linspace(0, cumulative[-1], nfe + 1), cumulative, fine)
    grid[0], grid[-1] = 0, 1
    if not np.all(np.diff(grid) > 0):
        raise RuntimeError("Invalid schedule")
    return grid


@torch.inference_mode()
def euler_sample(field, x0, grid, chunk):
    x = x0
    for t, s in zip(grid[:-1], grid[1:]):
        x = x + float(s - t) * velocity(field, x, float(t), chunk)
    return x


def sliced_wasserstein(x, y, projections):
    # Equal sample counts, 1D empirical W2 averaged across fixed projections.
    xp = np.sort(x @ projections.T, axis=0)
    yp = np.sort(y @ projections.T, axis=0)
    return float(np.sqrt(np.mean((xp - yp) ** 2)))


def endpoint_metrics(sample, ref, target, projections):
    error = np.linalg.norm(sample - ref, axis=1)
    return {"endpoint_l2_mean": float(error.mean()), "endpoint_l2_median": float(np.median(error)),
            "endpoint_l2_p90": float(np.quantile(error, 0.9)),
            "swd_reference": sliced_wasserstein(sample, ref, projections),
            "swd_target": sliced_wasserstein(sample, target, projections)}
