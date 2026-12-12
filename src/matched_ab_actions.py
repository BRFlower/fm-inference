"""Choose a matched-time RK or AB suffix from the original routing signals."""

import torch
import torch.nn.functional as F

from matched_ab import Prefix, finish, prepare_prefix


def prefix_signals(prefix, t1):
    """The original ten CIFAR-10 routing signals from the three cached queries."""
    x, k1 = prefix.x1, prefix.k1
    a_left = prefix.k_mid - prefix.k0
    a_right = k1 - prefix.k_mid

    def norm(value):
        return torch.linalg.vector_norm(value, dim=1)

    def rms(value):
        return value.square().mean(dim=1).sqrt()

    n0, n1 = norm(a_left), norm(a_right)
    acceleration_growth = (n1 - n0) / (n1 + n0).clamp_min(1e-8)
    acceleration_turn = 1 - (
        (a_left * a_right).sum(dim=1) / (n0 * n1).clamp_min(1e-8)
    ).clamp(-1, 1)
    relative_velocity_change = n1 / (norm(k1) + norm(prefix.k_mid)).clamp_min(1e-8)
    previous_endpoint = prefix.midpoint + (1 - 0.5 * t1) * prefix.k_mid
    endpoint = x + (1 - t1) * k1
    endpoint_drift = norm(endpoint - previous_endpoint) / (
        norm(endpoint) + norm(previous_endpoint)
    ).clamp_min(1e-8)
    state_rms, velocity_rms = rms(x), rms(k1)
    coarse = F.avg_pool2d(endpoint.reshape(len(x), 3, 32, 32), 4, 4).flatten(1)
    coarse_energy_fraction = coarse.square().mean(dim=1) / endpoint.square().mean(dim=1).clamp_min(1e-8)
    endpoint_clipped_fraction = (endpoint.abs() > 1).float().mean(dim=1)
    state_velocity_cosine = (x * k1).mean(dim=1) / (state_rms * velocity_rms).clamp_min(1e-8)
    return torch.stack(
        (acceleration_growth, acceleration_turn, relative_velocity_change, endpoint_drift,
         state_rms, velocity_rms, rms(endpoint), coarse_energy_fraction,
         endpoint_clipped_fraction, state_velocity_cosine),
        dim=1,
    )


@torch.inference_mode()
def sample_actions(field, x, t1, actions, chooser, chunk):
    """Return samples and their action indices, with six queries per sample."""
    if len(x) == 0 or not actions:
        raise ValueError("Expected at least one sample and one action")
    prefix = prepare_prefix(field, x, t1, chunk)
    ids = torch.as_tensor(chooser(prefix_signals(prefix, t1)), device=x.device)
    if ids.shape != (len(x),) or ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
        raise ValueError("The chooser must return one integer action per sample")
    ids = ids.long()

    sorted_ids, order = ids.sort(stable=True)
    used, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    groups = torch.stack((used, counts), dim=1).tolist()
    if groups[0][0] < 0 or groups[-1][0] >= len(actions):
        raise ValueError("Action index is outside the candidate pool")
    if len(groups) == 1:
        action = actions[groups[0][0]]
        return finish(field, prefix, t1, action["route"], action["method"], chunk), ids

    output = torch.empty_like(prefix.x1)
    start = 0
    for index, count in groups:
        positions = order.narrow(0, start, count)
        subprefix = Prefix(*(value.index_select(0, positions) for value in prefix))
        action = actions[index]
        result = finish(field, subprefix, t1, action["route"], action["method"], chunk)
        output.index_copy_(0, positions, result)
        start += count
    return output, ids
