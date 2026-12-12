"""RK2 and Adams–Bashforth suffixes on the same six query times."""

from typing import NamedTuple

import torch

from numerics import velocity


METHODS = ("rk2", "ab2", "ab3")


class Prefix(NamedTuple):
    x0: torch.Tensor
    k0: torch.Tensor
    midpoint: torch.Tensor
    k_mid: torch.Tensor
    x1: torch.Tensor
    k1: torch.Tensor


def query_times(t1, route):
    u, a, b = route
    if not (0 < t1 < u < 1 and 0 < a < 1 and 0 < b < 1):
        raise ValueError("Expected 0 < t1 < u < 1 and interior RK2 stages")
    return 0.0, 0.5 * t1, t1, t1 + a * (u - t1), u, u + b * (1 - u)


@torch.inference_mode()
def prepare_prefix(field, x, t1, chunk):
    """Compute the two midpoint calls and the accepted-node slope at t1."""
    k0 = velocity(field, x, 0.0, chunk)
    midpoint = x + 0.5 * t1 * k0
    k_mid = velocity(field, midpoint, 0.5 * t1, chunk)
    x1 = x + t1 * k_mid
    k1 = velocity(field, x1, t1, chunk)
    return Prefix(x, k0, midpoint, k_mid, x1, k1)


def _ab2(x, t, end, f, prev_t, prev_f):
    h = end - t
    return x + h * (f + h / (2 * (t - prev_t)) * (f - prev_f))


def _ab3(x, t, end, f, prev_t, prev_f, old_t, old_f):
    h = end - t
    # Integrate the quadratic interpolant on [0, 1] using the actual,
    # possibly unequal, distances from the current node to the old nodes.
    prev_distance = (t - prev_t) / h
    old_distance = (t - old_t) / h
    gap = (prev_t - old_t) / h
    prev_weight = -(1 / 3 + old_distance / 2) / (prev_distance * gap)
    old_weight = (1 / 3 + prev_distance / 2) / (old_distance * gap)
    return x + h * (f + prev_weight * (prev_f - f) + old_weight * (old_f - f))


@torch.inference_mode()
def finish(field, prefix, t1, route, method, chunk, *, return_boundary=False):
    """Advance from the shared prefix with three calls and optional state at u."""
    if method not in METHODS:
        raise ValueError(f"Unknown matched-time method: {method}")
    _, _, _, s, u, r = query_times(t1, route)
    _, a, b = route
    x1, k1 = prefix.x1, prefix.k1

    if method == "rk2":
        h = u - t1
        k_s = velocity(field, x1 + a * h * k1, s, chunk)
        x_u = x1 + h * (k_s if a == 0.5 else k1 + (k_s - k1) / (2 * a))
        k_u = velocity(field, x_u, u, chunk)
        h = 1 - u
        k_r = velocity(field, x_u + b * h * k_u, r, chunk)
        endpoint = x_u + h * (k_u + (k_r - k_u) / (2 * b))
    else:
        # Only accepted-node velocities enter AB, so the midpoint
        # stage from the startup step is not part of the history.
        x_s = _ab2(x1, t1, s, k1, 0.0, prefix.k0)
        k_s = velocity(field, x_s, s, chunk)
        if method == "ab2":
            x_u = _ab2(x_s, s, u, k_s, t1, k1)
            k_u = velocity(field, x_u, u, chunk)
            x_r = _ab2(x_u, u, r, k_u, s, k_s)
            k_r = velocity(field, x_r, r, chunk)
            endpoint = _ab2(x_r, r, 1.0, k_r, u, k_u)
        else:
            x_u = _ab3(x_s, s, u, k_s, t1, k1, 0.0, prefix.k0)
            k_u = velocity(field, x_u, u, chunk)
            x_r = _ab3(x_u, u, r, k_u, s, k_s, t1, k1)
            k_r = velocity(field, x_r, r, chunk)
            endpoint = _ab3(x_r, r, 1.0, k_r, u, k_u, s, k_s)

    return (endpoint, x_u) if return_boundary else endpoint
