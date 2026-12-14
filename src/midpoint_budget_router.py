"""Sample-dependent cross-NFE allocation with direct, paired generation timing."""
import argparse
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
import torch
import torch.nn.functional as F

from followup import atomic_json, freeze, log, read_json, rig
from midpoint_crossbudget import MixtureMoments, assign, noise_panel, previous_inputs
from midpoint_frontier import sample_fixed, sample_policy, static_method
from midpoint_router import ROUTES, objective
from midpoint_search import smoke_run
from numerics import velocity
from quality import sha
from reporting import write_csv
from study import sync


VERSION = 'midpoint-budget-router-v8.3'
BUDGETS = (5.2, 5.4, 5.5, 5.6, 5.8, 5.9, 6.0)
ROUTED_BUDGETS = BUDGETS[:5]
TRAIN_SEED, SELECT_SEED, PILOT_SEED, FULL_SEED, TIMING_SEED = range(202700, 202705)
ASSIGN_SEEDS = {'train': 1001, 'select': 1002, 'pilot': 1003, 'full': 1004, 'timing': 1005}
PILOT_SPEED_MIN = 2.
PILOT_FID_TOLERANCE = .1
TOLERANCES = (0., .05, .1, .2, .4)


def input_specs(args, smoke):
    if smoke:
        cfg, protocol, checkpoint, _, sources = smoke_run()
        methods = [
            static_method('tuned_fixed_5', [0, .4631, 1], [3, 2]),
            static_method('tuned_fixed_6', [0, .366, .833, 1], [2, 2, 2]),
            static_method('tuned_fixed_7', [0, .366, .838, 1], [3, 2, 2]),
            static_method('tuned_fixed_8', [0, .366, .902, 1], [3, 3, 2]),
        ]
        methods += [{'name': f'fixed_route_{r}', 'kind': 'fixed', 'nfe': 6,
                     'route': r, 't1': .366} for r in (1, 13)]
        anchors = {}
        for b in (5.8, 5.9, 6.):
            w = np.zeros(len(methods))
            w[0], w[3] = 1-(b-5)/3, (b-5)/3
            anchors[b] = w.tolist()
    else:
        cfg, protocol, checkpoint, methods, _, _, sources = previous_inputs(args.baseline, args.frontier)
        with zipfile.ZipFile(args.crossbudget) as z:
            prior = json.loads(z.read('config.json'))
            full = json.loads(z.read('full_metrics.json'))
            if (prior['version'] != 'midpoint-crossbudget-v8.2' or prior['sources'] != sources
                    or prior['primitives'] != methods or prior['checkpoint'] != checkpoint
                    or prior['fid_protocol'] != protocol):
                raise ValueError('Use the matching completed v4, v8.1 and v8.2 result archives.')
            anchors = {float(r['budget']): r['weights'] for r in full['mixtures']
                       if r['fid_n'] == 50000 and np.isfinite(r['fid'])}
            if not all(b in anchors for b in (5.8, 5.9, 6.)):
                raise ValueError('Missing the three v8.2 50k mixture anchors.')
            used = {v for k, v in prior.items() if k.endswith('_seed')} | set(cfg['fid_seeds'])
            if used & {TRAIN_SEED, SELECT_SEED, PILOT_SEED, FULL_SEED, TIMING_SEED}:
                raise ValueError('Noise seeds overlap previous experiments.')
        sources = dict(sources, v82_sha256=sha(args.crossbudget))
    # The fixed RK2 routes have exactly the same Butcher stages as the static representation.
    static = []
    for method in methods:
        if method['kind'] == 'fixed':
            u, a, b = ROUTES[method['route']]
            static.append(static_method(method['name'], [0, method['t1'], u, 1], [2, 2, 2], [.5, a, b]))
        else:
            static.append(method)
    return cfg, protocol, checkpoint, methods, static, anchors, sources


def signals(x, v):
    """Cheap observations available after the shared t=0 field evaluation."""
    image = x.reshape(-1, 3, 32, 32)
    speed = v.reshape_as(image)
    endpoint = image + speed
    columns = []
    for a in (image, speed, endpoint):
        columns.extend((a.mean((2, 3)), a.square().mean((2, 3)).sqrt(),
                        a.abs().mean((2, 3)), (a.abs() > 1).float().mean((2, 3)),
                        (a[:, :, 1:, :] - a[:, :, :-1, :]).square().mean((2, 3)).sqrt(),
                        (a[:, :, :, 1:] - a[:, :, :, :-1]).square().mean((2, 3)).sqrt(),
                        F.avg_pool2d(a, 8).flatten(1),
                        F.avg_pool2d(a.square(), 16).flatten(1)))
    columns.append((image * speed).mean((2, 3)))
    return torch.cat(columns, dim=1)


def random_policy(name, budget, weights):
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 0)
    weights[weights < 1e-10] = 0
    weights /= weights.sum()
    return {'name': name, 'budget': budget, 'weights': weights.tolist(), 'assignment': 'random'}


def normalized(observed, mean, std):
    return np.clip((observed - mean) / std, -4., 4.)


def quota_assignment(policy, observed, reference_labels):
    active = np.asarray(policy['active'], dtype=np.int64)
    slots = np.sort(reference_labels)
    local_slots = np.searchsorted(active, slots)
    design = normalized(observed, np.asarray(policy['mean']), np.asarray(policy['std']))
    scores = design @ np.asarray(policy['coef'])
    rows, columns = linear_sum_assignment(scores[:, local_slots])
    result = np.empty(len(reference_labels), dtype=np.int64)
    result[rows] = slots[columns]
    return result


def panel_assignment(policy, observed, reference_labels, window):
    if policy['assignment'] == 'random':
        return reference_labels
    return np.concatenate([quota_assignment(policy, observed[i:i+window], reference_labels[i:i+window])
                           for i in range(0, len(reference_labels), window)])


@torch.inference_mode()
def sample_window(field, x, methods, policy, reference_labels, chunk):
    if policy['assignment'] == 'adaptive':
        v = velocity(field, x, 0., chunk)
        labels = quota_assignment(policy, signals(x, v).cpu().numpy(), reference_labels)
    else:
        v = None
        labels = reference_labels
    if len(np.unique(labels)) == 1 and v is None:
        return sample_fixed(field, x, methods[int(labels[0])], chunk)
    y = torch.empty_like(x)
    for route in np.unique(labels):
        positions = torch.as_tensor(np.flatnonzero(labels == route), device=x.device)
        cached = None if v is None else v.index_select(0, positions)
        images = sample_fixed(field, x.index_select(0, positions), methods[int(route)], chunk, cached)
        y.index_copy_(0, positions, images)
    return y


def image_features(feature, images, batch):
    parts = []
    for group in images.split(batch):
        pixels = (group.reshape(-1, 3, 32, 32)*127.5+128).clamp(0, 255).to(torch.uint8)
        parts.append(feature(pixels).detach().float().cpu().numpy())
    return np.concatenate(parts)


@torch.inference_mode()
def collect_panel(directory, field, feature, device, cfg, methods, total, seed):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'panel.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            result = data['features'], data['signals']
            assert int(data['seed']) == seed and result[0].shape[:2] == (len(methods), total)
        log(f'Reused panel {seed}')
        return result
    batch, chunk = cfg['fid_batch'], cfg['chunk']
    noise = noise_panel(total, batch, seed)
    features = None
    observations = []
    started = time.perf_counter()
    for offset in range(0, total, batch):
        x = noise[offset:offset+batch].to(device)
        v = velocity(field, x, 0., chunk)
        observations.append(signals(x, v).cpu().numpy())
        for j, method in enumerate(methods):
            images = sample_fixed(field, x, method, chunk, v)
            if not torch.isfinite(images).all():
                raise FloatingPointError('Nonfinite calibration image')
            f = image_features(feature, images, batch)
            if features is None:
                features = np.empty((len(methods), total, f.shape[1]), dtype=np.float32)
            features[j, offset:offset+len(x)] = f
        if (offset//batch) % 8 == 0 or offset+len(x) == total:
            log(f'Panel {seed}: {offset+len(x)}/{total} noise samples, {len(methods)} routes')
    observed = np.concatenate(observations)
    if not np.isfinite(features).all() or not np.isfinite(observed).all():
        raise FloatingPointError('Nonfinite calibration features')
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as handle:
        np.savez(handle, features=features, signals=observed, seed=seed)
    temporary.replace(path)
    atomic_json(directory/'meta.json', {'seed': seed, 'samples': total,
                'network_calls': total*(1+sum(m['nfe']-1 for m in methods)),
                'seconds': time.perf_counter()-started})
    return features, observed


def select_baselines(train, select, metric, methods, anchors, output):
    """Freeze old high-budget anchors; strengthen low-budget random mixtures."""
    path = output/'baselines.json'
    if path.exists():
        return read_json(path)
    costs = np.asarray([m['nfe'] for m in methods], dtype=np.float64)
    fixed5 = np.eye(len(methods))[0]
    baseline = [random_policy('fixed_5', 5., fixed5)]
    model = MixtureMoments(train, metric)
    search_rows = []
    for b in BUDGETS:
        if b in anchors:
            w = anchors[b]
        else:
            alpha = (b-5)/.8
            start = (1-alpha)*fixed5+alpha*np.asarray(anchors[5.8])
            opt = minimize(model.objective, start, jac=True, method='SLSQP',
                           bounds=[(0., 1.)]*len(methods),
                           constraints=[{'type': 'eq', 'fun': lambda w: w.sum()-1,
                                         'jac': lambda w: np.ones_like(w)},
                                        {'type': 'eq', 'fun': lambda w: b-w@costs,
                                         'jac': lambda w: -costs}],
                           options={'maxiter': 18, 'ftol': 1e-6})
            candidates = [('diluted_v82', start), ('optimized', opt.x)]
            # Between a pure 5-NFE sampler and any single 6/7/8-NFE primitive.
            for j in range(1, len(methods)):
                w = np.zeros(len(methods))
                w[j] = (b-5)/(costs[j]-5)
                w[0] = 1-w[j]
                candidates.append((methods[j]['name'], w))
            rows = []
            for title, weights in candidates:
                if np.min(weights) < -1e-7 or abs(weights.sum()-1) > 1e-6 or abs(weights@costs-b) > 1e-6:
                    continue
                policy = random_policy(title, b, weights)
                labels = assign(policy['weights'], select.shape[1], ASSIGN_SEEDS['select'])
                fid = float(metric(select[labels, np.arange(len(labels))]))
                rows.append({'candidate': title, 'fid': fid, 'weights': policy['weights']})
            winner = min(rows, key=lambda r: r['fid'])
            w = winner['weights']
            search_rows.append({'budget': b, 'winner': winner['candidate'],
                                'optimizer_success': bool(opt.success), 'candidates': rows})
            log(f'Random mixture {b:g}: selection FID {winner["fid"]:.5f}, {winner["candidate"]}')
        policy = random_policy(f'mix_{b:g}', b, w)
        assert abs(np.asarray(policy['weights'])@costs-b) <= 1e-6
        baseline.append(policy)
    baseline.append(random_policy('fixed_6', 6., np.eye(len(methods))[1]))
    atomic_json(output/'mixture_search.json', search_rows)
    atomic_json(path, baseline)
    return baseline


def train_router(base, train, select, train_obs, select_obs, metric, device, window):
    """Fit per-route FID directional derivatives, enforcing hard route quotas."""
    weights = np.asarray(base['weights'])
    active = np.flatnonzero(weights > 0)
    train_labels = assign(weights, train.shape[1], ASSIGN_SEEDS['train'])
    select_labels = assign(weights, select.shape[1], ASSIGN_SEEDS['select'])
    mean = train_obs.mean(axis=0, dtype=np.float64)
    std = np.maximum(train_obs.std(axis=0, dtype=np.float64), 1e-5)
    design = normalized(train_obs.astype(np.float64), mean, std)
    f = torch.as_tensor(np.ascontiguousarray(train[active]), dtype=torch.float64, device=device)
    probs = torch.as_tensor(np.tile(weights[active], (len(design), 1)), dtype=torch.float64, device=device)
    covariance = design.T@design
    best = None
    rows = []
    random_fid = float(metric(select[select_labels, np.arange(len(select_labels))]))
    for step in range(3):
        fid, gradient, clipped = objective(f, probs, metric)
        targets = gradient.cpu().numpy()*len(design)
        targets -= targets.mean(axis=1, keepdims=True)
        # Ridge regression prevents early noise features from overfitting the route outcomes.
        next_policy = None
        next_score = float('inf')
        for ridge in (.1, 1.):
            coef = np.linalg.solve(covariance+ridge*len(design)*np.eye(design.shape[1]), design.T@targets)
            policy = dict(base, name=base['name'].replace('mix_', 'adaptive_'), assignment='adaptive',
                          active=active.tolist(), mean=mean.tolist(), std=std.tolist(), coef=coef.tolist(),
                          ridge=ridge, step=step)
            labels = panel_assignment(policy, select_obs, select_labels, window)
            value = float(metric(select[labels, np.arange(len(labels))]))
            rows.append({'step': step, 'ridge': ridge, 'selection_fid': value,
                         'linearization_fid': fid, 'clipped_eigenvalues': clipped})
            if best is None or value < best['selection_fid']:
                best = dict(policy, selection_fid=value, matched_selection_fid=random_fid)
            if value < next_score:
                next_score, next_policy = value, policy
        chosen = panel_assignment(next_policy, train_obs, train_labels, window)
        index = np.searchsorted(active, chosen)
        probs = F.one_hot(torch.as_tensor(index, device=device), num_classes=len(active)).double()
        log(f'{base["name"]}: router step {step}, held-out FID {next_score:.5f}, random {random_fid:.5f}')
    return best, rows


def calibrate(output, baseline, train, select, train_obs, select_obs, metric, device, window):
    policies = []
    for base in baseline:
        if base['budget'] not in ROUTED_BUDGETS or not base['name'].startswith('mix_'):
            continue
        if len(np.flatnonzero(base['weights'])) < 2:
            log(f'{base["name"]}: single-route baseline, cannot route')
            continue
        path = output/f'{base["name"]}_router.json'
        if path.exists():
            fitted = read_json(path)
        else:
            winner, rows = train_router(base, train, select, train_obs, select_obs, metric, device, window)
            fitted = {'policy': winner, 'selection': rows}
            atomic_json(path, fitted)
        policies.append(fitted['policy'])
    atomic_json(output/'policies.json', [*baseline, *policies])
    return policies


@torch.inference_mode()
def timed_pair(output, left, right, field, methods, cfg, device, window, blocks, phase,
               sampler=sample_window, seed=TIMING_SEED):
    cache = output/'pairs'
    cache.mkdir(exist_ok=True)
    path = cache/f'{phase}_{left["name"]}_vs_{right["name"]}.json'
    if path.exists():
        return read_json(path)
    chunk = cfg['chunk']
    costs = np.asarray([m['nfe'] for m in methods])
    rows = []
    for i in range(blocks+1):
        timing_seed = seed+i+(1000 if phase == 'full' else 0)
        x = noise_panel(window, cfg['fid_batch'], timing_seed).to(device)
        times, nfe = [None, None], [None, None]
        for index in ((0, 1) if i % 2 == 0 else (1, 0)):
            policy = (left, right)[index]
            # Strong reference knows all route assignments for this complete request in advance.
            labels = assign(policy['weights'], window, ASSIGN_SEEDS['timing']+i)
            nfe[index] = float(costs[labels].mean())
            sync(device)
            begin = time.perf_counter()
            y = sampler(field, x, methods, policy, labels, chunk)
            sync(device)
            times[index] = (time.perf_counter()-begin)*1000/window
            if not torch.isfinite(y).all():
                raise FloatingPointError('Nonfinite timed sample')
        if i:
            rows.append({'block': i, 'left_ms': times[0], 'right_ms': times[1],
                         'left_nfe': nfe[0], 'right_nfe': nfe[1],
                         'reduction_pct': 100*(1-times[0]/times[1])})
    gains = np.array([r['reduction_pct'] for r in rows])
    summary = {'phase': phase, 'left': left['name'], 'right': right['name'], 'blocks': blocks,
               'median_reduction_pct': float(np.median(gains)), 'p25': float(np.quantile(gains, .25)),
               'p75': float(np.quantile(gains, .75)), 'positive_blocks': int((gains > 0).sum()),
               'left_ms': float(np.median([r['left_ms'] for r in rows])),
               'right_ms': float(np.median([r['right_ms'] for r in rows]))}
    result = {'summary': summary, 'raw': rows}
    atomic_json(path, result)
    log(f'{phase} {left["name"]} vs {right["name"]}: {summary["median_reduction_pct"]:.2f}% latency reduction, '
        f'{summary["positive_blocks"]}/{blocks} blocks faster')
    return result


def speed_gate(summary):
    return summary['median_reduction_pct'] >= PILOT_SPEED_MIN and (
        summary['positive_blocks'] >= int(np.ceil(.75*summary['blocks'])))


@torch.inference_mode()
def evaluate(output, phase, policy, field, feature, metric, methods, cfg, device, window, total, seed):
    cache = output/phase
    cache.mkdir(exist_ok=True)
    path = cache/f'{policy["name"]}.json'
    if path.exists():
        return read_json(path)
    labels = assign(policy['weights'], total, ASSIGN_SEEDS[phase])
    costs = np.asarray([m['nfe'] for m in methods])
    noise = noise_panel(total, cfg['fid_batch'], seed)
    if policy['assignment'] == 'adaptive':
        groups = [(None, np.arange(i, min(i+window, total))) for i in range(0, total, window)]
    else:
        # Nonadaptive mixtures can group the entire job before running the network.
        groups = []
        for route in np.unique(labels):
            ids = np.flatnonzero(labels == route)
            groups.extend((route, ids[i:i+window]) for i in range(0, len(ids), window))
    generated = None
    seconds = 0.
    processed = 0
    # Warm up the actual adaptive and static paths, with the same chunk size.
    warmup = min(window, total)
    sample_window(field, noise[:warmup].to(device), methods, policy, labels[:warmup], cfg['chunk'])
    sync(device)
    for route, ids in groups:
        x = noise[torch.from_numpy(ids)].to(device)
        sync(device)
        begin = time.perf_counter()
        if route is None:
            y = sample_window(field, x, methods, policy, labels[ids], cfg['chunk'])
        else:
            y = sample_fixed(field, x, methods[int(route)], cfg['chunk'])
        sync(device)
        seconds += time.perf_counter()-begin
        if not torch.isfinite(y).all():
            raise FloatingPointError('Nonfinite generated image')
        f = image_features(feature, y, cfg['fid_batch'])
        if generated is None:
            generated = np.empty((total, f.shape[1]), dtype=np.float32)
        generated[ids] = f
        processed += len(ids)
        if processed//window % 10 == 0 or processed == total:
            log(f'{phase} {policy["name"]}: {processed}/{total} images')
    result = {'name': policy['name'], 'assignment': policy['assignment'], 'fid_n': total,
              'seed': seed, 'average_nfe': float(costs[labels].mean()),
              'counts': np.bincount(labels, minlength=len(methods)).tolist(),
              'fid': float(metric(generated)), 'generation_seconds': seconds,
              'ms_per_image': seconds*1000/total,
              'block_fids': [float(metric(part)) for part in np.array_split(generated, 5)] if phase == 'full' else []}
    atomic_json(path, result)
    log(f'{phase} {policy["name"]}: FID {result["fid"]:.5f}, {result["ms_per_image"]:.3f} ms/image')
    return result


def quality_matches(rows, paired=None):
    baseline = [r for r in rows if r['assignment'] == 'random']
    matches = []
    for candidate in rows:
        if candidate['assignment'] != 'adaptive':
            continue
        matched = next(r for r in baseline if r['name'] == candidate['name'].replace('adaptive_', 'mix_'))
        for tolerance in TOLERANCES:
            # Target the candidate's FID, also allowing the baseline small positive tolerances.
            eligible = [r for r in baseline if r['fid'] <= candidate['fid']+1e-12+tolerance]
            if paired is None:
                reference = min(eligible, key=lambda r: r['ms_per_image']) if eligible else None
            else:
                # Smallest candidate speedup corresponds to the fastest paired reference.
                reference = min(eligible, key=lambda r: paired[candidate['name'], r['name']]['median_reduction_pct']) if eligible else None
            comparison = paired[candidate['name'], reference['name']] if paired is not None and reference else None
            matches.append({'candidate': candidate['name'], 'tolerance': tolerance,
                            'candidate_fid': candidate['fid'], 'candidate_nfe': candidate['average_nfe'],
                            'matched_fid': matched['fid'], 'matched_fid_gain': matched['fid']-candidate['fid'],
                            'reference': reference['name'] if reference else None,
                            'reference_fid': reference['fid'] if reference else None,
                            'reference_nfe': reference['average_nfe'] if reference else None,
                            'grouped_reduction_pct': 100*(1-candidate['ms_per_image']/reference['ms_per_image'])
                            if reference else None,
                            'paired_reduction_pct': comparison['median_reduction_pct'] if comparison else None,
                            'paired_p25': comparison['p25'] if comparison else None,
                            'paired_p75': comparison['p75'] if comparison else None,
                            'positive_blocks': comparison['positive_blocks'] if comparison else None,
                            'timing_blocks': comparison['blocks'] if comparison else None})
    return matches


def save_results(output, phase, rows):
    atomic_json(output/f'{phase}_metrics.json', rows)
    write_csv(output/f'{phase}_frontier.csv', [{k: v for k, v in r.items() if k not in ('counts', 'block_fids')} for r in rows])
    matches = quality_matches(rows)
    if matches:
        write_csv(output/f'{phase}_quality_match.csv', matches)
    if phase == 'full':
        write_csv(output/'full_blocks.csv', [{'name': r['name'], 'block': i+1, 'fid': fid}
                 for r in rows for i, fid in enumerate(r['block_fids'])])
    return matches


def save_timings(output):
    all_pairs = [read_json(path) for path in sorted((output/'pairs').glob('*.json'))]
    if all_pairs:
        write_csv(output/'timing_summary.csv', [r['summary'] for r in all_pairs])
        write_csv(output/'timing_raw.csv', [{'phase': r['summary']['phase'], 'left': r['summary']['left'],
                 'right': r['summary']['right'], **row} for r in all_pairs for row in r['raw']])


def pack(output):
    target = output/'fm-midpoint-budget-router-results.zip'
    temporary = target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.csv'):
                z.write(path, path.relative_to(output).as_posix())
    temporary.replace(target)
    log(f'RESULTS_READY {target}')


def selfcheck(device, methods, original, cfg):
    class Counted:
        def __init__(self):
            self.calls = 0

        def __call__(self, x, t):
            self.calls += len(x)
            if torch.is_tensor(t):
                t = t.reshape(-1, 1)
            return .13*torch.tanh(x+t)+.1*t-.27*x

    x = noise_panel(17, 8, 23).to(device)
    for a, b in zip(methods, original):
        field = Counted()
        expected = sample_policy(field, x, b, cfg['chunk'])
        field.calls = 0
        first = velocity(field, x, 0., cfg['chunk'])
        actual = sample_fixed(field, x, a, cfg['chunk'], first)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        assert field.calls == len(x)*a['nfe']
    field = Counted()
    first = velocity(field, x, 0., cfg['chunk'])
    observation = signals(x, first).cpu().numpy()
    w = np.zeros(len(methods))
    w[0], w[3] = .7, .3
    labels = assign(w, len(x), 9)
    policy = dict(random_policy('check', 5.9, w), assignment='adaptive', active=[0, 3],
                  mean=[0.]*observation.shape[1], std=[1.]*observation.shape[1],
                  coef=np.random.default_rng(9).normal(size=(observation.shape[1], 2)).tolist())
    chosen = quota_assignment(policy, observation, labels)
    np.testing.assert_array_equal(np.sort(chosen), np.sort(labels))
    field.calls = 0
    result = sample_window(field, x, methods, policy, labels, cfg['chunk'])
    assert field.calls == sum(methods[i]['nfe'] for i in chosen)
    expected = torch.cat([sample_fixed(Counted(), x[i:i+1], methods[j], cfg['chunk'])
                          for i, j in enumerate(chosen)])
    torch.testing.assert_close(result, expected, atol=2e-6, rtol=2e-6)
    return {'cached_first_velocity': True, 'fixed_route_equivalence': True,
            'exact_route_quota': True, 'adaptive_nfe_count': True, 'output_order': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'smoke'))
    parser.add_argument('--baseline', type=Path, default=Path('fm-v4-pilot/fm-v4-results.zip'))
    parser.add_argument('--frontier', type=Path, default=Path('fm-midpoint-frontier/fm-midpoint-frontier-results.zip'))
    parser.add_argument('--crossbudget', type=Path, default=Path('fm-midpoint-crossbudget/fm-midpoint-crossbudget-results.zip'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('fm-checkpoints'))
    parser.add_argument('--fid-cache', type=Path, default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root', type=Path, default=Path('fm-checkpoints/cifar10'))
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--force-full', action='store_true', help='Confirm the best pilot even if the gate fails.')
    parser.add_argument('--window', type=int, default=512)
    parser.add_argument('--timing-blocks', type=int, default=8)
    args = parser.parse_args()
    smoke = args.stage == 'smoke'
    device = torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable.')
    if args.window < 32 or args.timing_blocks < 4 or (args.pilot_only and args.force_full):
        parser.error('Require window >=32, timing-blocks >=4 and at most one pilot/full override.')
    cfg, protocol, checkpoint, original, methods, anchors, sources = input_specs(args, smoke)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = False
    n, pilot_n, full_n, window, blocks = (64, 80, 100, 32, 2) if smoke else (
        4096, 10000, 50000, args.window, args.timing_blocks)
    output = args.out or Path('fm-midpoint-budget-router-smoke' if smoke else 'fm-midpoint-budget-router')
    output.mkdir(parents=True, exist_ok=True)
    freeze(output/'config.json', {'version': VERSION, 'sources': sources, 'checkpoint': checkpoint,
           'fid_protocol': protocol, 'primitives': methods, 'anchors': {str(k): v for k, v in anchors.items()},
           'budgets': list(BUDGETS), 'routed_budgets': list(ROUTED_BUDGETS), 'train_n': n, 'select_n': n,
           'pilot_n': pilot_n, 'full_n': full_n, 'window': window, 'timing_blocks': blocks,
           'seeds': [TRAIN_SEED, SELECT_SEED, PILOT_SEED, FULL_SEED, TIMING_SEED], 'assignment_seeds': ASSIGN_SEEDS,
           'runtime': {'torch': str(torch.__version__), 'device': str(device), 'dtype': cfg['dtype'],
                       'chunk': cfg['chunk'], 'fid_batch': cfg['fid_batch'],
                       'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}})
    atomic_json(output/'self_check.json', selfcheck(device, methods, original, cfg))
    status = {'stage': 'calibration', 'smoke': smoke}
    atomic_json(output/'status.json', status)
    field, feature, metric = rig(cfg, protocol, checkpoint, args, device)
    train, train_obs = collect_panel(output/'train_panel', field, feature, device, cfg, methods, n, TRAIN_SEED)
    select, select_obs = collect_panel(output/'select_panel', field, feature, device, cfg, methods, n, SELECT_SEED)
    baseline = select_baselines(train, select, metric, methods, anchors, output)
    routed = calibrate(output, baseline, train, select, train_obs, select_obs, metric, device, window)
    del train, select, train_obs, select_obs
    by_name = {p['name']: p for p in [*baseline, *routed]}
    status['stage'] = 'latency_gate'
    atomic_json(output/'status.json', status)
    passed = {}
    for policy in routed:
        references = [p for p in baseline if p['name'] in ('mix_5.8', 'mix_6') and p['budget'] > policy['budget']]
        outcomes = [timed_pair(output, policy, ref, field, methods, cfg, device, window, blocks, 'gate')['summary']
                    for ref in references]
        good = [r for r in outcomes if speed_gate(r)]
        if good or smoke or args.force_full:
            passed[policy['name']] = good
            matched = by_name[policy['name'].replace('adaptive_', 'mix_')]
            timed_pair(output, policy, matched, field, methods, cfg, device, window, blocks, 'matched')
        save_timings(output)
    status['speed_gate_passed'] = passed
    if not passed:
        status['stage'] = 'complete_no_latency_candidate'
        atomic_json(output/'status.json', status)
        pack(output)
        return
    status['stage'] = 'pilot_fid'
    atomic_json(output/'status.json', status)
    pilot_methods = [*baseline, *[by_name[name] for name in passed]]
    pilot = [evaluate(output, 'pilot', p, field, feature, metric, methods, cfg, device, window, pilot_n, PILOT_SEED)
             for p in pilot_methods]
    save_results(output, 'pilot', pilot)
    pilot_by = {r['name']: r for r in pilot}
    ranked = []
    for name, outcomes in passed.items():
        row = pilot_by[name]
        matched = pilot_by[name.replace('adaptive_', 'mix_')]
        for comparison in outcomes:
            ref = pilot_by[comparison['right']]
            if row['fid'] <= ref['fid']+PILOT_FID_TOLERANCE and row['fid'] < matched['fid']:
                ranked.append((comparison['median_reduction_pct'], name))
    selected = list(dict.fromkeys(name for _, name in sorted(ranked, reverse=True)))[:2]
    if not selected and (smoke or args.force_full):
        selected = [min(passed, key=lambda name: pilot_by[name]['fid'])]
    status['full_selected'] = selected
    if args.pilot_only or not selected:
        status['stage'] = 'complete_pilot_only' if args.pilot_only else 'complete_no_quality_candidate'
        atomic_json(output/'status.json', status)
        pack(output)
        return
    freeze(output/'full_selection.json', selected)
    status['stage'] = 'full_confirmation'
    atomic_json(output/'status.json', status)
    full = [evaluate(output, 'full', p, field, feature, metric, methods, cfg, device, window, full_n, FULL_SEED)
            for p in [*baseline, *[by_name[name] for name in selected]]]
    save_results(output, 'full', full)
    full_by_name = {r['name']: r for r in full}
    pair_keys = {(name, r['name']) for name in selected for r in full if r['assignment'] == 'random'
                 and r['fid'] <= full_by_name[name]['fid']+max(TOLERANCES)+1e-12}
    pair_keys.update((name, name.replace('adaptive_', 'mix_')) for name in selected)
    final_timing = {}
    for name, ref in sorted(pair_keys):
        final_timing[name, ref] = timed_pair(output, by_name[name], by_name[ref], field, methods, cfg, device, window, blocks, 'full')['summary']
        save_timings(output)
    write_csv(output/'full_quality_match.csv', quality_matches(full, final_timing))
    save_timings(output)
    status['stage'] = 'complete_full'
    atomic_json(output/'status.json', status)
    pack(output)


if __name__ == '__main__':
    main()
