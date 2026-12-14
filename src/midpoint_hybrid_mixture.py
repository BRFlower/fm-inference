"""Test a frozen trajectory-adaptive RK2 solver inside a strong across-budget mixture."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import minimize
import torch

from followup import atomic_json, freeze, log, read_json, rig
from midpoint_budget_router import (
    input_specs, collect_panel as fixed_panel, timed_pair, speed_gate,
)
from midpoint_crossbudget import (
    assign, collect_panel as solver_panel, generate_mixture, MixtureMoments, previous_inputs,
)
from midpoint_frontier import sample_policy
from midpoint_router import routed_sample
from quality import sha
from reporting import write_csv


VERSION = 'midpoint-hybrid-mixture-v8.4'
BUDGETS = (5.4, 5.5, 5.6, 5.7, 5.8, 6.0)
TRAIN_SEED, SELECT_SEED = 202700, 202701  # Reuse the previous offline feature panels.
PILOT_SEED, FULL_SEED, TIMING_SEED = 202720, 202721, 202730
SELECT_ASSIGN = (1101, 1102)
PILOT_ASSIGN, FULL_ASSIGN = 1103, 1104
TOLERANCES = (0., .05, .1, .2, .4)
MIN_ROUTER_SHARE = .05


def inputs(args, smoke):
    cfg, protocol, checkpoint, _, fixed, anchors, sources = input_specs(args, smoke)
    if smoke:
        from midpoint_budget_router import random_policy
        # Use the same fixed and variable-time branches as the real implementation.
        router = {'name': 'trajectory_router_6', 'kind': 'router', 'nfe': 6, 'shortlist': [1, 13],
                  'dims': [3], 'mean': [.05], 'std': [.05], 'weight': [[1., -1.]],
                  'bias': [0., 0.], 'assignment': 'argmax', 'shift': 0, 't1': .366}
        old_weights = {}
        for b in (5.2, 5.4, 5.5, 5.6, 5.8, 5.9, 6.):
            w = np.zeros(len(fixed))
            w[0], w[3] = 1-(b-5)/3, (b-5)/3
            old_weights[b] = random_policy(f'mix_{b:g}', b, w)['weights']
        archive_config = None
    else:
        _, _, _, _, router, _, _ = previous_inputs(args.baseline, args.frontier)
        router = dict(router, name='trajectory_router_6')
        with zipfile.ZipFile(args.budget_router) as z:
            archive_config = json.loads(z.read('config.json'))
            status = json.loads(z.read('status.json'))
            old_rows = json.loads(z.read('pilot_metrics.json'))
            policies = json.loads(z.read('baselines.json'))
        if (archive_config['version'] != 'midpoint-budget-router-v8.3'
                or archive_config['sources'] != sources or archive_config['primitives'] != fixed
                or archive_config['checkpoint'] != checkpoint or archive_config['fid_protocol'] != protocol
                or status['smoke'] or archive_config['seeds'][:2] != [TRAIN_SEED, SELECT_SEED]):
            raise ValueError('Expected the matching v8.3 pilot and original fixed primitives.')
        if {PILOT_SEED, FULL_SEED, TIMING_SEED} & set(archive_config['seeds']):
            raise ValueError('New evaluation noise overlaps v8.3.')
        old_weights = {float(r['budget']): r['weights'] for r in policies if r['name'].startswith('mix_')
                       and any(x['name'] == r['name'] and x['fid_n'] == 10000 for x in old_rows)}
        if not all(b in old_weights for b in (5.4, 5.5, 5.6, 5.8, 6.)):
            raise ValueError('Expected v8.3 mixture pilot evidence.')
        sources = dict(sources, v83_sha256=sha(args.budget_router))
    shuffle = dict(router, name='shuffled_router_6', shift=1)
    return cfg, protocol, checkpoint, fixed, router, shuffle, old_weights, archive_config, sources


def archival_panel(output, args, prior, fixed, field, feature, metric, router, cfg, device, n, seed, name):
    previous = args.prior_cache/name
    if (not args.no_reuse and prior is not None and (previous/'panel.npz').exists()
            and (args.prior_cache/'config.json').exists()):
        if read_json(args.prior_cache/'config.json') != prior:
            raise ValueError('v8.3 panel config differs from the supplied archive. Use --no-reuse.')
        with np.load(previous/'panel.npz', allow_pickle=False) as data:
            features = data['features']
            if features.shape[:2] != (len(fixed), n) or int(data['seed']) != seed:
                raise ValueError('Invalid reused panel.')
        log(f'Reused v8.3 {name}: {features.shape}')
    else:
        features, _ = fixed_panel(output/name/'fixed', field, feature, device, cfg, fixed, n, seed)
    new_path = output/name/'adaptive'
    new_path.parent.mkdir(parents=True, exist_ok=True)
    new, meta = solver_panel(new_path, field, feature, metric, device, cfg, [router], n, seed)
    atomic_json(output/name/'source.json', {'seed': seed, 'reused_v83': bool(
        not args.no_reuse and prior is not None and (previous/'panel.npz').exists()
        and (args.prior_cache/'config.json').exists()), 'router_panel': meta})
    return np.concatenate([features, new], axis=0)


def normalize(w):
    w = np.maximum(np.asarray(w, dtype=np.float64), 0.)
    w[w < 1e-10] = 0.
    return w/w.sum()


def policy(name, budget, w, family):
    # Append an extra component for the shuffled version used only during evaluation.
    w = normalize(w)
    return {'name': name, 'budget': float(budget), 'family': family, 'weights': [*w.tolist(), 0.],
            'router_share': float(w[-1])}


def prior_weights(old, budget):
    if budget in old:
        return np.asarray(old[budget], dtype=np.float64)
    low = max(b for b in old if b < budget)
    high = min(b for b in old if b > budget)
    alpha = (budget-low)/(high-low)
    return (1-alpha)*np.asarray(old[low])+alpha*np.asarray(old[high])


def fit_weights(train, select, metric, methods, old, output):
    path = output/'selection.json'
    if path.exists():
        return read_json(path)
    costs = np.asarray([m['nfe'] for m in methods], dtype=np.float64)
    model = MixtureMoments(train, metric)
    rows = []
    baseline, hybrid, shuffled = [], [], []
    for b in BUDGETS:
        previous = np.append(prior_weights(old, b), 0.)
        fixed5 = np.eye(len(methods))[0]
        router_only = np.eye(len(methods))[-1]
        two_route = (6-b)*fixed5+(b-5)*router_only

        def optimize(initial, router_bounds):
            result = minimize(model.objective, initial, jac=True, method='SLSQP',
                              bounds=[(0., 1.)]*(len(methods)-1)+[router_bounds],
                              constraints=[{'type': 'eq', 'fun': lambda w: w.sum()-1,
                                            'jac': lambda w: np.ones_like(w)},
                                           {'type': 'eq', 'fun': lambda w: b-w@costs,
                                            'jac': lambda w: -costs}],
                              options={'maxiter': 24, 'ftol': 1e-6})
            return result.x, bool(result.success)

        def pick(candidates, minimum=0.):
            candidates_data = []
            seen = set()
            for title, w in candidates:
                if min(w) < -1e-7 or abs(w.sum()-1) > 1e-6 or abs(w@costs-b) > 1e-6 or w[-1] < minimum-1e-7:
                    continue
                w = normalize(w)
                key = tuple(np.round(w, 9))
                if key in seen:
                    continue
                seen.add(key)
                values = []
                for seed in SELECT_ASSIGN:
                    labels = assign(w, select.shape[1], seed)
                    values.append(float(metric(select[labels, np.arange(len(labels))])))
                candidates_data.append({'candidate': title, 'weights': w.tolist(),
                                        'fid_mean': float(np.mean(values)), 'fids': values})
            return min(candidates_data, key=lambda row: row['fid_mean']), candidates_data

        fixed_opt, fixed_ok = optimize(previous, (0., 0.))
        fixed_candidates = [('prior', previous), ('optimized', fixed_opt)]
        # The interpolated/new budget also has all feasible 5-to-higher-NFE pairs.
        if b not in old:
            for j in range(1, len(methods)-1):
                w = np.zeros(len(methods))
                w[j] = (b-5)/(costs[j]-5)
                w[0] = 1-w[j]
                fixed_candidates.append((methods[j]['name'], w))
        fixed_winner, fixed_search = pick(fixed_candidates)
        w0 = np.asarray(fixed_winner['weights'])
        alpha = MIN_ROUTER_SHARE/(b-5)
        initial = (1-alpha)*w0+alpha*two_route
        unrestricted, free_ok = optimize(w0, (0., 1.))
        forced, forced_ok = optimize(initial, (MIN_ROUTER_SHARE, 1.))
        hybrid_candidates = [('router_minimum', initial), ('free_optimization', unrestricted),
                             ('positive_router_optimization', forced), ('5_and_router', two_route)]
        six = np.flatnonzero((costs == 6) & (np.arange(len(costs)) != len(costs)-1))
        for fraction in (.25, .5, 1.):
            w = w0.copy()
            w[-1] += fraction*w[six].sum()
            w[six] *= 1-fraction
            hybrid_candidates.append((f'replace_{fraction:g}_of_fixed6', w))
        winner, hybrid_search = pick(hybrid_candidates, MIN_ROUTER_SHARE)
        fixed_p = policy(f'mix_{b:g}', b, w0, 'fixed_mixture')
        hybrid_p = policy(f'hybrid_{b:g}', b, winner['weights'], 'hybrid')
        shuffle_p = dict(hybrid_p, name=f'shuffled_{b:g}', family='shuffled')
        shuffle_p['weights'] = [*hybrid_p['weights'][:-2], 0., hybrid_p['weights'][-2]]
        baseline.append(fixed_p)
        if b in old and not np.allclose(w0, previous, rtol=0., atol=1e-9):
            # Retest the actual former strong control even if a new calibration panel favors a refit.
            baseline.append(policy(f'prior_mix_{b:g}', b, previous, 'fixed_mixture'))
        hybrid.append(hybrid_p)
        shuffled.append(shuffle_p)
        rows.append({'budget': b, 'fixed': fixed_winner, 'hybrid': winner,
                     'unconstrained_router_share': float(unrestricted[-1]),
                     'optimizer_status': [fixed_ok, free_ok, forced_ok],
                     'fixed_candidates': fixed_search, 'hybrid_candidates': hybrid_search})
        log(f'Budget {b:g}: fixed FID {fixed_winner["fid_mean"]:.5f}, hybrid FID {winner["fid_mean"]:.5f}, '
            f'router {hybrid_p["router_share"]:.1%}')
    baseline.insert(0, policy('fixed_5', 5., np.eye(len(methods))[0], 'fixed'))
    baseline.append(policy('fixed_6', 6., np.eye(len(methods))[1], 'fixed'))
    for b in (5.2, 5.9):
        if b in old:
            baseline.append(policy(f'mix_{b:g}', b, np.append(old[b], 0.), 'fixed_mixture'))
    baseline.sort(key=lambda p: (p['budget'], p['name']))
    result = {'baseline': baseline, 'hybrid': hybrid, 'shuffled': shuffled, 'search': rows}
    atomic_json(path, result)
    return result


@torch.inference_mode()
def grouped_sample(field, x, methods, policy, labels, chunk, batch):
    y = torch.empty_like(x)
    for route in np.unique(labels):
        ids = np.flatnonzero(labels == route)
        for offset in range(0, len(ids), batch):
            index = torch.as_tensor(ids[offset:offset+batch], device=x.device)
            generated = sample_policy(field, x.index_select(0, index), methods[int(route)], chunk)
            y.index_copy_(0, index, generated)
    return y


def evaluate(output, phase, policies, field, feature, metric, device, cfg, methods, n, seed, assignment_seed):
    directory = output/phase
    directory.mkdir(exist_ok=True)
    rows = []
    for p in policies:
        row = generate_mixture(directory/p['name'], field, feature, metric, device, cfg,
                               methods, p, n, seed, assignment_seed, phase == 'full')
        rows.append(dict(row, family=p['family'], router_share=p['router_share']))
    atomic_json(output/f'{phase}_metrics.json', rows)
    write_csv(output/f'{phase}_frontier.csv', [{k: r[k] for k in (
        'name', 'family', 'budget', 'realized_average_nfe', 'router_share', 'fid_n', 'fid', 'generation_ms_per_image')}
        for r in rows])
    if phase == 'full':
        write_csv(output/'full_blocks.csv', [{'name': r['name'], 'block': i+1, 'fid': f}
                  for r in rows for i, f in enumerate(r['block_fids'])])
    return rows


def comparison_rows(rows, paired):
    by = {r['name']: r for r in rows}
    fixed = [r for r in rows if r['family'] in ('fixed', 'fixed_mixture')]
    ablations = []
    matches = []
    for a in (r for r in rows if r['family'] == 'hybrid'):
        b = min((r for r in fixed if r['budget'] == a['budget']), key=lambda r: r['fid'])
        s = by[a['name'].replace('hybrid_', 'shuffled_')]
        ablations.append({'hybrid': a['name'], 'average_nfe': a['realized_average_nfe'],
                          'router_share': a['router_share'], 'fid': a['fid'], 'fixed_mix': b['name'], 'fixed_mix_fid': b['fid'],
                          'shuffled_fid': s['fid'], 'gain_vs_fixed_mix': b['fid']-a['fid'],
                          'gain_vs_shuffle': s['fid']-a['fid'],
                          'grouped_reduction_vs_fixed_pct': 100*(1-a['generation_ms_per_image']/b['generation_ms_per_image'])})
        for tol in TOLERANCES:
            feasible = [r for r in fixed if r['fid'] <= a['fid']+tol+1e-12]
            if feasible and all((a['name'], r['name']) in paired for r in feasible):
                ref = min(feasible, key=lambda r: paired[a['name'], r['name']]['median_reduction_pct'])
            else:
                ref = min(feasible, key=lambda r: r['generation_ms_per_image']) if feasible else None
            timing = paired.get((a['name'], ref['name'])) if ref else None
            matches.append({'hybrid': a['name'], 'fid': a['fid'], 'tolerance': tol,
                            'reference': ref['name'] if ref else None, 'ref_fid': ref['fid'] if ref else None,
                            'ref_nfe': ref['realized_average_nfe'] if ref else None,
                            'grouped_reduction_pct': 100*(1-a['generation_ms_per_image']/ref['generation_ms_per_image']) if ref else None,
                            'paired_reduction_pct': timing['median_reduction_pct'] if timing else None,
                            'positive_blocks': timing['positive_blocks'] if timing else None,
                            'timing_blocks': timing['blocks'] if timing else None})
    return ablations, matches


def report_timing(output):
    rows = [read_json(p) for p in sorted((output/'pairs').glob('*.json'))]
    if rows:
        write_csv(output/'timing_summary.csv', [r['summary'] for r in rows])
        write_csv(output/'timing_raw.csv', [{'phase': r['summary']['phase'], 'left': r['summary']['left'],
                 'right': r['summary']['right'], **x} for r in rows for x in r['raw']])


def pack(output):
    target = output/'fm-midpoint-hybrid-mixture-results.zip'
    temp = target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.csv'):
                z.write(path, path.relative_to(output).as_posix())
    temp.replace(target)
    log(f'RESULTS_READY {target}')


def selfcheck(field, device, router, shuffle, cfg):
    # A shift must preserve every route count even if the selection distribution is uneven.
    from midpoint_crossbudget import noise_panel
    x = noise_panel(37, cfg['fid_batch'], 19).to(device)
    first, ids = routed_sample(field, x, router, cfg['chunk'])
    second, shifted = routed_sample(field, x, shuffle, cfg['chunk'])
    torch.testing.assert_close(shifted, ids.roll(1), rtol=0, atol=0)
    assert first.shape == second.shape == x.shape
    return {'matched_router_counts': True, 'same_nfe': router['nfe'] == shuffle['nfe']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'smoke'))
    parser.add_argument('--baseline', type=Path, default=Path('fm-v4-pilot/fm-v4-results.zip'))
    parser.add_argument('--frontier', type=Path, default=Path('fm-midpoint-frontier/fm-midpoint-frontier-results.zip'))
    parser.add_argument('--crossbudget', type=Path, default=Path('fm-midpoint-crossbudget/fm-midpoint-crossbudget-results.zip'))
    parser.add_argument('--budget-router', type=Path, default=Path('fm-midpoint-budget-router/fm-midpoint-budget-router-results.zip'))
    parser.add_argument('--prior-cache', type=Path, default=Path('fm-midpoint-budget-router'))
    parser.add_argument('--no-reuse', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('fm-checkpoints'))
    parser.add_argument('--fid-cache', type=Path, default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root', type=Path, default=Path('fm-checkpoints/cifar10'))
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--force-full', action='store_true')
    args = parser.parse_args()
    if args.pilot_only and args.force_full:
        parser.error('Choose at most one of --pilot-only and --force-full.')
    smoke = args.stage == 'smoke'
    device = torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable.')
    cfg, protocol, checkpoint, fixed, router, shuffle, old, prior, sources = inputs(args, smoke)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = False
    n, pilot_n, full_n, window, blocks = (64, 80, 100, 32, 2) if smoke else (4096, 10000, 50000, 512, 8)
    methods = [*fixed, router, shuffle]
    output = args.out or Path('fm-midpoint-hybrid-mixture-smoke' if smoke else 'fm-midpoint-hybrid-mixture')
    output.mkdir(parents=True, exist_ok=True)
    freeze(output/'config.json', {'version': VERSION, 'sources': sources, 'checkpoint': checkpoint, 'fid_protocol': protocol,
           'methods': methods, 'budgets': list(BUDGETS), 'n': n, 'pilot_n': pilot_n, 'full_n': full_n,
           'seeds': [TRAIN_SEED, SELECT_SEED, PILOT_SEED, FULL_SEED, TIMING_SEED],
           'assignment_seeds': [*SELECT_ASSIGN, PILOT_ASSIGN, FULL_ASSIGN],
           'window': window, 'timing_blocks': blocks, 'runtime': {'torch': str(torch.__version__),
           'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
           'dtype': cfg['dtype'], 'chunk': cfg['chunk'], 'fid_batch': cfg['fid_batch']}})
    field, feature, metric = rig(cfg, protocol, checkpoint, args, device)
    if smoke:
        original = field
        field = lambda x, t: original(x, t.reshape(-1, 1) if torch.is_tensor(t) else t)
    atomic_json(output/'self_check.json', selfcheck(field, device, router, shuffle, cfg))
    status = {'stage': 'calibration', 'smoke': smoke}
    atomic_json(output/'status.json', status)
    if (output/'selection.json').exists():
        selection = read_json(output/'selection.json')
    else:
        train = archival_panel(output, args, prior, fixed, field, feature, metric, router, cfg, device, n, TRAIN_SEED, 'train_panel')
        select = archival_panel(output, args, prior, fixed, field, feature, metric, router, cfg, device, n, SELECT_SEED, 'select_panel')
        selection = fit_weights(train, select, metric, methods[:-1], old, output)
        del train, select
    baseline, hybrid, shuffled = (selection[k] for k in ('baseline', 'hybrid', 'shuffled'))
    all_policies = [*baseline, *hybrid, *shuffled]
    by_policy = {p['name']: p for p in all_policies}
    status['stage'] = 'pilot'
    atomic_json(output/'status.json', status)
    pilot = evaluate(output, 'pilot', all_policies, field, feature, metric, device, cfg, methods, pilot_n, PILOT_SEED, PILOT_ASSIGN)
    by_row = {r['name']: r for r in pilot}

    def sampler(field, x, methods, policy, labels, chunk):
        return grouped_sample(field, x, methods, policy, labels, chunk, cfg['fid_batch'])

    def pair(a, b, phase):
        timing = timed_pair(output, by_policy[a], by_policy[b], field, methods, cfg, device, window, blocks,
                            phase, sampler=sampler, seed=TIMING_SEED)['summary']
        report_timing(output)
        return timing

    pilot_pairs = {}
    ranked = []
    for p in hybrid:
        name = p['name']
        a = by_row[name]
        b = min((r for r in pilot if r['family'] in ('fixed', 'fixed_mixture') and r['budget'] == a['budget']),
                key=lambda r: r['fid'])
        s = by_row[name.replace('hybrid_', 'shuffled_')]
        if a['fid'] >= min(b['fid'], s['fid']) and not (smoke or args.force_full):
            continue
        eligible = [r for r in pilot if r['family'] in ('fixed', 'fixed_mixture')
                    and abs(r['fid']-a['fid']) <= .1]
        if not eligible:
            continue
        for ref in eligible:
            timing = pair(name, ref['name'], 'pilot')
            pilot_pairs[name, ref['name']] = timing
            if (a['fid'] < b['fid'] and a['fid'] < s['fid'] and a['fid'] <= ref['fid']+.1
                    and speed_gate(timing)):
                ranked.append((timing['median_reduction_pct'], name))
    ablations, matches = comparison_rows(pilot, pilot_pairs)
    write_csv(output/'pilot_ablations.csv', ablations)
    write_csv(output/'pilot_quality_match.csv', matches)
    chosen = list(dict.fromkeys(name for _, name in sorted(ranked, reverse=True)))[:2]
    if not chosen and (smoke or args.force_full):
        chosen = [max(ablations, key=lambda r: min(r['gain_vs_fixed_mix'], r['gain_vs_shuffle']))['hybrid']]
    status['full_selected'] = chosen
    if args.pilot_only or not chosen:
        status['stage'] = 'complete_pilot_only' if args.pilot_only else 'complete_no_hybrid_candidate'
        atomic_json(output/'status.json', status)
        pack(output)
        return
    freeze(output/'full_selection.json', chosen)
    status['stage'] = 'full'
    atomic_json(output/'status.json', status)
    confirmation = [*baseline, *[by_policy[name] for name in chosen],
                    *[by_policy[name.replace('hybrid_', 'shuffled_')] for name in chosen]]
    full = evaluate(output, 'full', confirmation, field, feature, metric, device, cfg, methods, full_n, FULL_SEED, FULL_ASSIGN)
    full_by = {r['name']: r for r in full}
    paired = {}
    for name in chosen:
        references = {r['name'] for r in full if r['family'] in ('fixed', 'fixed_mixture')
                      and r['fid'] <= full_by[name]['fid']+max(TOLERANCES)}
        references.add(name.replace('hybrid_', 'mix_'))
        references.add(name.replace('hybrid_', 'shuffled_'))
        for ref in sorted(references):
            paired[name, ref] = pair(name, ref, 'full')
    ablations, matches = comparison_rows(full, paired)
    write_csv(output/'full_ablations.csv', ablations)
    write_csv(output/'full_quality_match.csv', matches)
    status['stage'] = 'complete_full'
    atomic_json(output/'status.json', status)
    pack(output)


if __name__ == '__main__':
    main()
