"""Five-query Adams–Bashforth suffixes sharing the AB6 prefix through u."""

import torch

from matched_ab import _ab2, _ab3, query_times
from numerics import velocity


def _step(method, x, t, end, f, prev_t, prev_f, old_t, old_f):
    if method == "ab2":
        return _ab2(x, t, end, f, prev_t, prev_f)
    return _ab3(x, t, end, f, prev_t, prev_f, old_t, old_f)


def _through_u(field, prefix, t1, route, method, chunk):
    if method not in ("ab2", "ab3"):
        raise ValueError(f"Unknown five-query AB method: {method}")
    _, _, _, s, u, r = query_times(t1, route)
    x_s = _ab2(prefix.x1, t1, s, prefix.k1, 0.0, prefix.k0)
    k_s = velocity(field, x_s, s, chunk)
    x_u = _step(method, x_s, s, u, k_s, t1, prefix.k1, 0.0, prefix.k0)
    k_u = velocity(field, x_u, u, chunk)
    return s, u, r, x_u, k_s, k_u


@torch.inference_mode()
def finish_ab5(field, prefix, t1, route, method, chunk):
    """Advance with two more queries at s and u, then extrapolate to one."""
    s, u, _, x_u, k_s, k_u = _through_u(field, prefix, t1, route, method, chunk)
    return _step(method, x_u, u, 1.0, k_u, s, k_s, t1, prefix.k1)


@torch.inference_mode()
def finish_ab_pair(field, prefix, t1, route, method, chunk):
    """Return the five- and six-query endpoints from one shared set of calls."""
    s, u, r, x_u, k_s, k_u = _through_u(field, prefix, t1, route, method, chunk)
    y5 = _step(method, x_u, u, 1.0, k_u, s, k_s, t1, prefix.k1)
    x_r = _step(method, x_u, u, r, k_u, s, k_s, t1, prefix.k1)
    k_r = velocity(field, x_r, r, chunk)
    y6 = _step(method, x_r, r, 1.0, k_r, u, k_u, s, k_s)
    return y5, y6
