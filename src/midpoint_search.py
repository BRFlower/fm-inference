"""Compare direct FID search and cubic-interaction proposals at 6 NFE."""
import argparse
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from calibration import method_spec, noise, sample
from followup import atomic_json, eval_cached, freeze, load_baseline, log, read_json, rig, schedule_id
from numerics import reference_path
from quality import sha
from reporting import write_csv


PROBE_SEED = 202656
SCREEN_SEED = 202657
CONFIRM_SEED = 202658
NFE = 6
PROBES = 5
PROPOSAL_EVALS = 6


def midpoint(name, grid):
    return method_spec(name, 'midpoint', grid, 0, 0.)


def previous_run(baseline_path, followup_path):
    cfg, protocol, checkpoint, methods, _ = load_baseline(baseline_path)
    baseline_hash = sha(baseline_path)
    with zipfile.ZipFile(followup_path) as archive:
        if json.loads(archive.read('baseline.json'))['sha256'] != baseline_hash:
            raise ValueError('The original v4 archive does not match the v4.1 archive.')
        selection = json.loads(archive.read('screen/selection.json'))
        selected = selection['method']
        confirmation = json.loads(archive.read('confirm_10000/config.json'))
        selected_id = schedule_id(selected)
        for seed in confirmation['seeds']:
            result = json.loads(archive.read(f'confirm_10000/{seed}/{selected_id}.json'))
            if result['fid_n'] != 10000 or result['fid_seed'] != seed or not np.isfinite(result['fid']):
                raise ValueError('The v4.1 candidate is missing a complete confirmation measurement.')
    if (selected['nfe'] != NFE or selected['solver'] != 'midpoint'
            or not any(schedule_id(m) == schedule_id(selected) for m in confirmation['candidates'])):
        raise ValueError('Expected a verified 6-NFE Midpoint grid in the v4.1 archive.')
    used_seeds = set(cfg['fid_seeds']) | set(confirmation['seeds']) | {selection['screen_result']['fid_seed']}
    if used_seeds & {PROBE_SEED, SCREEN_SEED, CONFIRM_SEED}:
        raise ValueError('The new evaluation noise seeds overlap a previous run.')
    anchors = [dict(selected, name='v41_midpoint_6'),
               dict(methods[6]['uniform_midpoint'], name='uniform_midpoint_6'),
               dict(methods[8]['uniform_midpoint'], name='uniform_midpoint_8')]
    return cfg, protocol, checkpoint, anchors, {'v4_sha256': baseline_hash, 'v41_sha256': sha(followup_path)}


def smoke_run():
    cfg = {'mode': 'smoke', 'models': ['synthetic'], 'dtype': 'fp32', 'chunk': 8,
           'fid_batch': 8, 'warmup': True, 'cpu_threads': 4}
    protocol = {'metric': 'synthetic_smoke_distance_NOT_FID', 'feature_dim': 12}
    anchors = [midpoint('v41_midpoint_6', np.linspace(0, 1, 4)**.8),
               midpoint('uniform_midpoint_6', np.linspace(0, 1, 4)),
               midpoint('uniform_midpoint_8', np.linspace(0, 1, 5))]
    return cfg, protocol, {}, anchors, {'mode': 'synthetic smoke test'}


def candidate_pool(anchors, amplitude=.24):
    center = np.asarray(anchors[0]['grid'])
    steps = np.diff(center)
    radius = amplitude * np.minimum(steps[:-1], steps[1:])
    choices = np.linspace(-1., 1., 7)
    pool = {schedule_id(m): m for m in anchors[:2]}
    for i, x in enumerate(choices):
        for j, y in enumerate(choices):
            grid = center.copy()
            grid[1:-1] += radius * [x, y]
            method = midpoint(f'grid_{i}_{j}', grid)
            pool.setdefault(schedule_id(method), method)
    return center, radius, pool


def cubic_predictions(center, radius, probe_deltas, changes):
    """Predict endpoint shifts from signed single-node probes and a cubic cross term."""
    h = np.diff(center)
    q = []
    r = []
    for k, eps in enumerate(radius):
        minus, plus = probe_deltas[k]
        q.append((plus + minus) / (6 * eps**2))
        r.append((plus - minus) / (2 * eps))
    a0, a1_left = 3 * h[:2]**2 + radius[0]**2
    a1_right, a2 = 3 * h[1:]**2 + radius[1]**2
    b1_left = (a0 * q[0] - h[0] * r[0]) / (a0 * h[1] + h[0] * a1_left)
    b1_right = (a2 * q[1] + h[2] * r[1]) / (h[2] * a1_right + a2 * h[1])
    b1 = (b1_left + b1_right) / 2
    b0 = (q[0] - h[1] * b1) / h[0]
    b2 = (q[1] - h[1] * b1) / h[2]

    additive = np.zeros_like(b1)
    for k, (s, eps, bdiff) in enumerate(zip(changes, radius, (b0 - b1, b1 - b2))):
        minus, plus = probe_deltas[k]
        additive += ((plus - minus) * (s / (2 * eps))
                     + (plus + minus) * (s**2 / (2 * eps**2))
                     + bdiff * (s**3 - s * eps**2))
    u, v = changes
    cross = b1 * (-6 * h[1] * u * v + 3 * u**2 * v - 3 * u * v**2)
    return additive, additive + cross


def self_check():
    center = np.array([0., .41, .73, 1.])
    radius = np.array([.08, .06])
    coefficients = np.arange(1., 13.).reshape(3, 2, 2) / 7

    def error(grid):
        return np.einsum('i,ijk->jk', np.diff(grid)**3, coefficients)

    base = error(center)
    probes = []
    for k, eps in enumerate(radius):
        pair = []
        for delta in (-eps, eps):
            grid = center.copy()
            grid[k + 1] += delta
            pair.append(error(grid) - base)
        probes.append(pair)
    changes = np.array([.021, -.035])
    grid = center.copy()
    grid[1:-1] += changes
    _, prediction = cubic_predictions(center, radius, probes, changes)
    np.testing.assert_allclose(prediction, error(grid) - base, atol=1e-12, rtol=1e-11)


@torch.inference_mode()
def rank_proposals(field, device, chunk, center, radius, pool, count, ref_steps):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    initial = noise(count, PROBE_SEED, device)
    reference = reference_path(field, initial, ref_steps, chunk, False)
    base = sample(field, initial, center, chunk, 'midpoint')
    base_error = (base - reference).cpu().numpy().astype(np.float64)
    probes = []
    for k, eps in enumerate(radius):
        pair = []
        for delta in (-eps, eps):
            grid = center.copy()
            grid[k + 1] += delta
            endpoint = sample(field, initial, grid, chunk, 'midpoint')
            pair.append((endpoint - base).cpu().numpy().astype(np.float64))
        probes.append(pair)
    scores = []
    for sid, method in pool.items():
        changes = np.asarray(method['grid'])[1:-1] - center[1:-1]
        additive, interaction = cubic_predictions(center, radius, probes, changes)
        scores.append({'schedule_id': sid, 'method': method['name'],
                       'additive_rms': float(np.sqrt(np.mean((base_error + additive)**2, axis=1)).mean()),
                       'interaction_rms': float(np.sqrt(np.mean((base_error + interaction)**2, axis=1)).mean())})
    return scores, time.perf_counter() - start


def direct_candidate(pool, selected, rows, center, radius, trial):
    """Space-filling probes followed by FID-guided local refinement in the same pool."""
    available = [sid for sid in pool if sid not in selected]

    def coordinates(sid):
        return (np.asarray(pool[sid]['grid'])[1:-1] - center[1:-1]) / radius

    if trial < 2:
        points = np.stack([coordinates(sid) for sid in selected])
        return max(available, key=lambda sid: min(np.linalg.norm(points - coordinates(sid), axis=1)))
    best = min(rows, key=lambda row: row['fid'])['schedule_id']
    return min(available, key=lambda sid: np.linalg.norm(coordinates(sid) - coordinates(best)))


def evaluate_branch(directory, anchors, pool, rank, count, field, feature, metric, device, cfg,
                    center, radius):
    ids = [schedule_id(m) for m in anchors[:2]]
    rows = []
    for trial in range(count):
        if trial >= len(ids):
            if rank is None:
                sid = direct_candidate(pool, ids, rows, center, radius, trial - 2)
            else:
                sid = next(sid for sid in rank if sid not in ids)
            ids.append(sid)
        rows.append(eval_cached(directory, field, feature, metric, pool[ids[trial]], device, cfg, SCREEN_SEED))
    return rows


def pack(output):
    target = output / 'fm-midpoint-search-results.zip'
    temp = output / '.fm-midpoint-search-results.zip.tmp'
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
        names = ('config.json', 'proposal_scores.json', 'screen_metrics.csv', 'search_costs.csv',
                 'winners.json', 'confirm_metrics.csv')
        paths = [output / name for name in names]
        for cache in ('screen_cache', 'confirm_cache'):
            paths.extend(sorted((output / cache).glob('*.json')))
        for path in paths:
            if path.is_file():
                archive.write(path, path.relative_to(output))
    temp.replace(target)
    log(f'RESULTS_READY {target.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['run', 'screen', 'confirm', 'smoke'])
    parser.add_argument('--baseline', type=Path, default=Path('fm-v4-pilot/fm-v4-results.zip'))
    parser.add_argument('--followup', type=Path, default=Path('fm-v4-followup/fm-v4-followup-results.zip'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('fm-checkpoints'))
    parser.add_argument('--fid-cache', type=Path, default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root', type=Path, default=Path('fm-checkpoints/cifar10'))
    parser.add_argument('--no-download', action='store_true')
    args = parser.parse_args()
    smoke = args.stage == 'smoke'
    device = torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in the active Python environment.')
    args.out = args.out or Path('fm-midpoint-search-smoke' if smoke else 'fm-midpoint-search')
    output = args.out
    cfg, protocol, checkpoint, anchors, sources = (
        smoke_run() if smoke else previous_run(args.baseline, args.followup))
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = False
    self_check()

    screen_n = 24 if smoke else 4096
    confirm_n = 40 if smoke else 10000
    ref_steps = 4 if smoke else 64
    warmup_count = min(screen_n, cfg['fid_batch']) if cfg['warmup'] else 0
    query_cost = NFE * (screen_n + warmup_count)
    probe_cost_per_noise = 4 * ref_steps + PROBES * NFE
    probe_count = (query_cost + probe_cost_per_noise - 1) // probe_cost_per_noise
    proxy_cost = probe_count * probe_cost_per_noise
    budget = PROPOSAL_EVALS * query_cost + proxy_cost
    direct_count = budget // query_cost
    center, radius, pool = candidate_pool(anchors)
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / 'config.json', {
        'version': 'midpoint-search-v5.0', 'sources': sources, 'checkpoint': checkpoint, 'fid_protocol': protocol,
        'runtime': {'torch': str(torch.__version__), 'numpy': np.__version__, 'device': str(device),
                    'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                    'dtype': cfg['dtype'], 'fid_batch': cfg['fid_batch'], 'chunk': cfg['chunk']},
        'probe_seed': PROBE_SEED, 'screen_seed': SCREEN_SEED, 'confirm_seed': CONFIRM_SEED,
        'screen_n': screen_n, 'confirm_n': confirm_n, 'ref_steps': ref_steps, 'probe_count': probe_count,
        'budget': {'query_network_calls': query_cost, 'reference_network_calls': 4 * ref_steps * probe_count,
                   'probe_network_calls': PROBES * NFE * probe_count, 'cap': budget,
                   'interaction_total': budget, 'direct_total': direct_count * query_cost},
        'anchors': anchors, 'pool': pool})
    selected_path = output / 'winners.json'
    if args.stage == 'confirm' and not selected_path.exists():
        parser.error('Run screen first and reuse the same --out.')

    field, feature, metric = rig(cfg, protocol, checkpoint, args, device)
    if args.stage != 'confirm':
        rank_path = output / 'proposal_scores.json'
        if rank_path.exists():
            ranking = read_json(rank_path)
        else:
            log(f'Ranking {len(pool)} grids with {probe_count} paired single-node probes')
            scores, elapsed = rank_proposals(field, device, cfg['chunk'], center, radius, pool,
                                             probe_count, ref_steps)
            ranking = {'proxy_seconds': elapsed, 'scores': scores}
            atomic_json(rank_path, ranking)
        rank = [row['schedule_id'] for row in sorted(ranking['scores'], key=lambda row: row['interaction_rms'])]
        directory = output / 'screen_cache'
        directory.mkdir(exist_ok=True)
        log(f'Offline budget {budget} calls: interaction {PROPOSAL_EVALS} FID queries + probes; direct {direct_count} FID queries')
        screen_cfg = {**cfg, 'fid_n': screen_n}
        direct = evaluate_branch(directory, anchors, pool, None, direct_count, field, feature, metric,
                                 device, screen_cfg, center, radius)
        interaction = evaluate_branch(directory, anchors, pool, rank, PROPOSAL_EVALS, field, feature,
                                      metric, device, screen_cfg, center, radius)
        all_rows = [{'branch': branch, **row} for branch, rows in [('direct', direct), ('interaction', interaction)]
                    for row in rows]
        write_csv(output / 'screen_metrics.csv', all_rows)
        write_csv(output / 'search_costs.csv', [
            {'branch': branch, 'fid_queries': len(rows),
             'fid_network_calls': len(rows) * query_cost, 'proxy_network_calls': calls,
             'total_network_calls': len(rows) * query_cost + calls,
             'fid_seconds_standalone': sum(row['total_seconds'] for row in rows),
             'proxy_seconds': seconds}
            for branch, rows, calls, seconds in [('direct', direct, 0, 0.),
                                                 ('interaction', interaction, proxy_cost, ranking['proxy_seconds'])]
        ])
        winners = {branch: min(rows, key=lambda row: row['fid']) for branch, rows in
                   [('direct', direct), ('interaction', interaction)]}
        atomic_json(selected_path, winners)
        for branch, row in winners.items():
            log(f'{branch} selected {row["name"]} with screening score {row["fid"]:.4f}')

    if args.stage != 'screen':
        directory = output / 'confirm_cache'
        directory.mkdir(exist_ok=True)
        winners = read_json(selected_path)
        confirmation = [dict(pool[row['schedule_id']], name=f'{branch}_selected')
                        for branch, row in winners.items()] + anchors
        confirm_cfg = {**cfg, 'fid_n': confirm_n}
        rows = [eval_cached(directory, field, feature, metric, method, device, confirm_cfg, CONFIRM_SEED)
                for method in confirmation]
        write_csv(output / 'confirm_metrics.csv', rows)
        for row in rows:
            log(f'{row["name"]}: FID {row["fid"]:.4f}, {row["generation_ms_per_image"]:.3f} ms/image')
    pack(output)


if __name__ == '__main__':
    main()
