"""Matched two-solver controls and request-size latency for the frozen v8.4 hybrid."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from followup import atomic_json, freeze, log, read_json, rig
from midpoint_budget_router import timed_pair
from midpoint_crossbudget import assign
from midpoint_hybrid_mixture import inputs, evaluate, grouped_sample, report_timing, selfcheck
from quality import sha
from reporting import write_csv


VERSION = 'midpoint-two-group-v8.5'
PILOT_SEED, FULL_SEED, TIMING_SEED = 202750, 202751, 202760
PILOT_ASSIGN, FULL_ASSIGN = 1151, 1152
TARGET = 5.5


def spec(name, weights, methods, family, budget=None):
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != len(methods) or np.min(w) < -1e-8 or abs(w.sum()-1) > 1e-8:
        raise ValueError('Invalid policy weights')
    nfe = float(w@np.asarray([m['nfe'] for m in methods]))
    if budget is not None and abs(budget-nfe) > 1e-6:
        raise ValueError('Mixture budget mismatch')
    return {'name': name, 'weights': w.tolist(), 'budget': nfe if budget is None else budget,
            'family': family, 'router_share': float(w[-2]+w[-1])}


def policies_from_previous(args, smoke, methods, old, sources):
    if smoke:
        index = len(methods)-2
        weights = np.zeros(len(methods)); weights[0] = weights[index] = .5
        hybrid = spec('hybrid_5.5', weights, methods, 'hybrid', TARGET)
        weights[index], weights[index+1] = 0., .5
        shuffled = spec('shuffled_5.5', weights, methods, 'shuffled', TARGET)
        controls = [spec(f'mix_{b:g}', [*old[b], 0., 0.], methods, 'fixed_mixture', b)
                    for b in (5.4, 5.5, 5.6)]
    else:
        with zipfile.ZipFile(args.hybrid) as z:
            config = json.loads(z.read('config.json'))
            status = json.loads(z.read('status.json'))
            saved = json.loads(z.read('selection.json'))
            full = json.loads(z.read('full_metrics.json'))
        if (config['version'] != 'midpoint-hybrid-mixture-v8.4' or config['sources'] != sources
                or config['methods'] != methods or status['stage'] != 'complete_full'
                or not any(r['name'] == 'hybrid_5.5' and r['fid_n'] == 50000 for r in full)):
            raise ValueError('Use the matching completed v8.4 result archive.')
        hybrid = next(p for p in saved['hybrid'] if p['name'] == 'hybrid_5.5')
        shuffled = next(p for p in saved['shuffled'] if p['name'] == 'shuffled_5.5')
        if not np.isclose(hybrid['weights'][0], .5) or not np.isclose(hybrid['weights'][-2], .5):
            raise ValueError('Expected frozen 50/50 5-NFE and adaptive 6-NFE hybrid.')
        controls = [p for p in saved['baseline'] if p['budget'] in (5.4, 5.5, 5.6)]
        sources = dict(sources, v84_sha256=sha(args.hybrid))
    pairs = []
    for i, method in enumerate(methods[1:-2], start=1):
        weight = (TARGET-5)/(method['nfe']-5)
        w = np.zeros(len(methods))
        w[0], w[i] = 1-weight, weight
        pairs.append(spec('pair_'+method['name'], w, methods, 'fixed_pair', TARGET))
    return [hybrid, shuffled, *controls, *pairs], sources


def select_confirmation(rows, policies):
    by = {p['name']: p for p in policies}
    pairs = [r for r in rows if r['family'] == 'fixed_pair']
    exact = [r for r in pairs if np.isclose(by[r['name']]['weights'][0], .5)]
    best_six = min(exact, key=lambda r: r['fid'])['name']
    best_pair = min(pairs, key=lambda r: r['fid'])['name']
    forced = ['pair_tuned_fixed_6', best_six, best_pair]
    chosen = [p['name'] for p in policies if p['family'] != 'fixed_pair' or p['name'] in forced]
    return {'names': chosen, 'best_fixed6_pair': best_six, 'best_two_group_pair': best_pair}


def launches(policies, methods, sizes, chunk, seed=1153):
    costs = np.array([m['nfe'] for m in methods], dtype=np.int64)
    rows = []
    for p in policies:
        for n in sizes:
            labels = assign(p['weights'], n, seed)
            counts = np.bincount(labels, minlength=len(costs))
            forwards = (counts+chunk-1)//chunk
            rows.append({'name': p['name'], 'images': n, 'route_groups': int(np.count_nonzero(counts)),
                         'single_sample_nfe': int(counts@costs), 'network_forward_batches': int(forwards@costs),
                         'full_batch_equivalent_utilization': float((counts@costs)/(chunk*(forwards@costs)))})
    return rows


def summary(output, phase, rows, timing=None):
    timing = timing or {}
    h = next(r for r in rows if r['name'] == 'hybrid_5.5')
    refs = [r for r in rows if r['name'] != h['name']]
    comparisons = []
    for row in refs:
        paired = timing.get(row['name'], {})
        comparisons.append({'hybrid': h['name'], 'reference': row['name'], 'reference_family': row['family'],
                            'hybrid_nfe': h['realized_average_nfe'], 'reference_nfe': row['realized_average_nfe'],
                            'hybrid_fid': h['fid'], 'reference_fid': row['fid'], 'fid_gain': row['fid']-h['fid'],
                            'grouped_reduction_pct': 100*(1-h['generation_ms_per_image']/row['generation_ms_per_image']),
                            'paired_512_reduction_pct': paired.get('median_reduction_pct'),
                            'paired_512_positive_blocks': paired.get('positive_blocks')})
    write_csv(output/f'{phase}_comparison.csv', comparisons)
    if phase == 'full':
        matches = []
        for tol in (0., .05, .1, .2, .4):
            eligible = [r for r in comparisons if r['reference_family'] != 'shuffled'
                        and r['reference_fid'] <= h['fid']+tol+1e-12]
            ref = min(eligible, key=lambda r: r['paired_512_reduction_pct']) if eligible else None
            matches.append({'tolerance': tol, 'hybrid_fid': h['fid'],
                            'reference': ref['reference'] if ref else None,
                            'reference_fid': ref['reference_fid'] if ref else None,
                            'reference_nfe': ref['reference_nfe'] if ref else None,
                            'paired_512_reduction_pct': ref['paired_512_reduction_pct'] if ref else None,
                            'grouped_reduction_pct': ref['grouped_reduction_pct'] if ref else None})
        write_csv(output/'full_quality_match.csv', matches)


def pack(output):
    target = output/'fm-midpoint-two-group-results.zip'
    temp = target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.csv'):
                z.write(path, path.relative_to(output).as_posix())
    temp.replace(target)
    log(f'RESULTS_READY {target}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'smoke'))
    parser.add_argument('--baseline', type=Path, default=Path('fm-v4-pilot/fm-v4-results.zip'))
    parser.add_argument('--frontier', type=Path, default=Path('fm-midpoint-frontier/fm-midpoint-frontier-results.zip'))
    parser.add_argument('--crossbudget', type=Path, default=Path('fm-midpoint-crossbudget/fm-midpoint-crossbudget-results.zip'))
    parser.add_argument('--budget-router', type=Path, default=Path('fm-midpoint-budget-router/fm-midpoint-budget-router-results.zip'))
    parser.add_argument('--hybrid', type=Path, default=Path('fm-midpoint-hybrid-mixture/fm-midpoint-hybrid-mixture-results.zip'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('fm-checkpoints'))
    parser.add_argument('--fid-cache', type=Path, default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root', type=Path, default=Path('fm-checkpoints/cifar10'))
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--pilot-only', action='store_true')
    args = parser.parse_args()
    smoke = args.stage == 'smoke'
    device = torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    cfg, protocol, checkpoint, fixed, router, shuffle, old, _, sources = inputs(args, smoke)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = False
    methods = [*fixed, router, shuffle]
    policies, sources = policies_from_previous(args, smoke, methods, old, sources)
    n, full_n = (80, 100) if smoke else (10000, 50000)
    sizes = [16, 32, 64] if smoke else [128, 512, 2048]
    main_size = sizes[1]
    blocks = [2, 2, 2] if smoke else [8, 8, 4]
    output = args.out or Path('fm-midpoint-two-group-smoke' if smoke else 'fm-midpoint-two-group')
    output.mkdir(parents=True, exist_ok=True)
    freeze(output/'config.json', {'version': VERSION, 'sources': sources, 'checkpoint': checkpoint,
           'fid_protocol': protocol, 'methods': methods, 'policies': policies, 'pilot_n': n, 'full_n': full_n,
           'seeds': [PILOT_SEED, FULL_SEED, TIMING_SEED], 'sizes': sizes, 'timing_blocks': blocks,
           'runtime': {'torch': str(torch.__version__), 'device': str(device),
                       'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                       'dtype': cfg['dtype'], 'chunk': cfg['chunk'], 'fid_batch': cfg['fid_batch']}})
    field, feature, metric = rig(cfg, protocol, checkpoint, args, device)
    if smoke:
        original = field
        field = lambda x, t: original(x, t.reshape(-1, 1) if torch.is_tensor(t) else t)
    atomic_json(output/'self_check.json', selfcheck(field, device, router, shuffle, cfg))
    write_csv(output/'batch_launches.csv', launches(policies, methods, [*sizes, full_n], cfg['chunk']))
    atomic_json(output/'status.json', {'stage': 'pilot', 'smoke': smoke})
    pilot = evaluate(output, 'pilot', policies, field, feature, metric, device, cfg, methods, n, PILOT_SEED, PILOT_ASSIGN)
    summary(output, 'pilot', pilot)
    selection = select_confirmation(pilot, policies)
    freeze(output/'full_selection.json', selection)
    if args.pilot_only:
        atomic_json(output/'status.json', {'stage': 'complete_pilot_only', 'smoke': smoke, **selection})
        pack(output)
        return
    frozen = [p for p in policies if p['name'] in selection['names']]
    atomic_json(output/'status.json', {'stage': 'full', 'smoke': smoke, **selection})
    full = evaluate(output, 'full', frozen, field, feature, metric, device, cfg, methods, full_n, FULL_SEED, FULL_ASSIGN)
    by = {p['name']: p for p in frozen}

    def sampler(field, x, methods, policy, labels, chunk):
        return grouped_sample(field, x, methods, policy, labels, chunk, cfg['fid_batch'])

    timing = {}
    extra = {selection['best_fixed6_pair'], 'mix_5.5', 'shuffled_5.5'}
    for size, count in zip(sizes, blocks):
        refs = [p['name'] for p in frozen if p['name'] != 'hybrid_5.5'
                and (size == main_size or p['name'] in extra)]
        for name in refs:
            pair = timed_pair(output, by['hybrid_5.5'], by[name], field, methods, cfg, device, size, count,
                              f'request_{size}', sampler=sampler, seed=TIMING_SEED+size)['summary']
            if size == main_size:
                timing[name] = pair
            report_timing(output)
    summary(output, 'full', full, timing)
    atomic_json(output/'status.json', {'stage': 'complete_full', 'smoke': smoke, **selection})
    pack(output)


if __name__ == '__main__':
    main()
