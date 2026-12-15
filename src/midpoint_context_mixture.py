"""Joint mixture-FID calibration and matched two-group speed/quality benchmark."""
import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import minimize
import torch

from followup import atomic_json, freeze, log, read_json, rig
from midpoint_budget_router import collect_panel as collect_fixed_panel, timed_pair
from midpoint_crossbudget import assign, collect_panel as collect_solvers, MixtureMoments, noise_panel
from midpoint_hybrid_mixture import (
    inputs, evaluate, grouped_sample, prior_weights, report_timing, selfcheck,
)
from midpoint_router import (
    ROUTES, SIGNALS, collect_panel as collect_routes, route_prefix, context_signals,
    panel_assign, fid_and_covariance_gradient, routed_sample,
)
from quality import Distance
from midpoint_two_group import policies_from_previous, select_confirmation, launches, summary as matched_summary
from reporting import write_csv


VERSION = 'midpoint-context-mixture-v8.6'
BUDGETS = (5.2, 5.3, 5.4, 5.45, 5.475, 5.5, 5.6)
ROUTE_SEEDS = (202686, 202687)
FIXED_SEEDS = (202700, 202701)
PILOT_SEED, FULL_SEED, TIMING_SEED = 202780, 202781, 202790
PILOT_ASSIGN, FULL_ASSIGN = 1201, 1202
SELECT_ASSIGN = (1203, 1204)
TOLERANCES = (0., .05, .1, .2, .4)


def make_policy(name, budget, indices, weights, count, family, router_share=0.):
    w = np.zeros(count, dtype=np.float64)
    w[indices] = weights
    return {'name': name, 'budget': float(budget), 'weights': w.tolist(), 'family': family,
            'router_share': float(router_share)}


def load_route_panel(output, args, cfg, protocol, checkpoint, router, field, feature, device, n, index):
    name = ('train_panel', 'select_panel')[index]
    seed = ROUTE_SEEDS[index]
    directory = output/name
    directory.mkdir(parents=True, exist_ok=True)
    previous = args.route_cache/name
    source = args.route_cache/'config.json'
    reuse = False
    # Older full 18-route panels can be reused with their original noises.
    if not args.no_reuse and not args.stage == 'smoke' and source.exists() and (previous/'panel.npz').exists():
        prior = read_json(source)
        runtime = prior.get('runtime', {})
        reuse = (prior.get('version') == 'midpoint-router-v8.0' and prior.get('checkpoint') == checkpoint
                 and prior.get('fid_protocol') == protocol and prior.get('t1') == router['t1']
                 and prior.get('routes') == ROUTES and prior.get('signals') == SIGNALS
                 and prior.get(('train_seed', 'select_seed')[index]) == seed
                 and prior.get(('train_n', 'select_n')[index]) == n
                 and all(runtime.get(k) == cfg[k] for k in ('dtype', 'fid_batch', 'chunk')))
    if reuse:
        with np.load(previous/'panel.npz', allow_pickle=False) as archive:
            features, base = archive['features'], archive['signals']
        if features.shape[:2] != (len(ROUTES), n) or base.shape != (n, len(SIGNALS)):
            raise ValueError('Invalid existing route panel')
        log(f'Reused v8.0 {name}: {features.shape}')
    else:
        features, base, _ = collect_routes(directory/'routes', field, feature, device, cfg,
                                           router['t1'], n, seed)
    path = directory/'context_observations.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            observed = archive['observations']
            assert int(archive['seed']) == seed and len(observed) == n
    else:
        parts = []
        batch = cfg['fid_batch']
        with torch.inference_mode():
            for noise in noise_panel(n, batch, seed).split(batch):
                x, v, signals = route_prefix(field, noise.to(device), router['t1'], cfg['chunk'])
                parts.append(context_signals(x, v, router['t1'], signals).cpu().numpy())
        observed = np.concatenate(parts)
        temp = path.with_suffix('.npz.tmp')
        with temp.open('wb') as handle:
            np.savez(handle, observations=observed, seed=seed)
        temp.replace(path)
    # Use the base signals that produced the cached routes, and independently check their alignment.
    difference = float(np.max(np.abs(base-observed[:, :len(SIGNALS)])))
    if difference > 2e-3 and reuse:
        log(f'Cached prefix differs by {difference:g}; regenerating the route panel')
        features, base, _ = collect_routes(directory/'routes', field, feature, device, cfg,
                                           router['t1'], n, seed)
        reuse = False
        difference = float(np.max(np.abs(base-observed[:, :len(SIGNALS)])))
    if difference > 2e-3:
        raise ValueError(f'Generated prefix signals do not match: max difference {difference:g}')
    observed[:, :len(SIGNALS)] = base
    atomic_json(directory/'source.json', {'seed': seed, 'reused_v80': reuse, 'prefix_max_difference': difference,
                                          'samples': n, 'observations': observed.shape[1]})
    return features, observed


def fixed_cache(output, args, prior, fixed, field, feature, device, cfg, n, index):
    name = ('train_panel', 'select_panel')[index]
    seed = FIXED_SEEDS[index]
    previous = args.fixed_cache/name/'panel.npz'
    config = args.fixed_cache/'config.json'
    if (not args.no_reuse and prior is not None and previous.exists() and config.exists()
            and read_json(config) == prior):
        with np.load(previous, allow_pickle=False) as archive:
            f = archive['features']
            assert int(archive['seed']) == seed and f.shape[:2] == (len(fixed), n)
        log(f'Reused v8.3 {name}: {f.shape}')
        return f
    f, _ = collect_fixed_panel(output/f'fixed_{name}', field, feature, device, cfg, fixed, n, seed)
    return f


class ContextObjective:
    """FID and directional route costs for the combined 5/6-NFE distribution."""
    def __init__(self, fixed_features, route_features, metric, device):
        self.routes = route_features
        self.metric = metric
        self.device = device
        self.n = len(fixed_features)
        fixed = torch.as_tensor(fixed_features, dtype=torch.float64, device=device)
        self.mu5 = fixed.mean(0)
        self.raw5 = fixed.T@fixed/self.n

    @torch.no_grad()
    def gradient(self, chosen, fraction):
        n, device = self.n, self.device
        six = torch.as_tensor(self.routes[chosen, np.arange(n)], dtype=torch.float64, device=device)
        mean = (1-fraction)*self.mu5+fraction*six.mean(0)
        raw = (1-fraction)*self.raw5+fraction*(six.T@six/n)
        covariance = (raw-torch.outer(mean, mean))*n/(n-1)
        fid, gradient, clipped = fid_and_covariance_gradient(self.metric, mean, covariance)
        g = torch.as_tensor(gradient, dtype=torch.float64, device=device)
        real = torch.as_tensor(self.metric.mu, dtype=torch.float64, device=device)
        scores = []
        # Per-route streaming bounds GPU memory even when all 18 candidates are used.
        for f in self.routes:
            centered = torch.as_tensor(f, dtype=torch.float64, device=device)-mean
            score = 2*(centered@(mean-real)) + (n/(n-1))*((centered@g)*centered).sum(1)
            scores.append(score.cpu().numpy())
        target = np.stack(scores, axis=1)
        target -= target.mean(axis=1, keepdims=True)
        return fid, target, clipped


def check_context_gradient():
    rng = np.random.default_rng(23)
    fixed = rng.normal(size=(40, 5))
    routes = rng.normal(size=(3, 40, 5))
    metric = Distance(rng.normal(size=5), np.eye(5))
    chosen = np.zeros(40, dtype=int)
    p = .4
    objective = ContextObjective(fixed, routes, metric, torch.device('cpu'))
    _, target, _ = objective.gradient(chosen, p)
    n = len(fixed)
    i, r = 3, 2
    base = (1-p)*fixed.mean(0)+p*routes[0].mean(0)
    raw = ((1-p)*fixed.T@fixed+p*routes[0].T@routes[0])/n
    delta_mu = p*(routes[r, i]-routes[0, i])/n
    delta_raw = p*(np.outer(routes[r, i], routes[r, i])-np.outer(routes[0, i], routes[0, i]))/n
    def distance(epsilon):
        mu = base+epsilon*delta_mu
        covariance = (raw+epsilon*delta_raw-np.outer(mu, mu))*n/(n-1)
        return metric.moments_distance(mu, covariance)
    eps = 1e-4
    numerical = (distance(eps)-distance(-eps))/(2*eps)
    analytic = p*(target[i, r]-target[i, 0])/n
    np.testing.assert_allclose(analytic, numerical, atol=1e-7, rtol=1e-5)
    return True


def check_extended_sampler(device, t1, chunk):
    class Counted:
        def __init__(self):
            self.calls = 0
        def __call__(self, x, t):
            self.calls += len(x)
            if torch.is_tensor(t):
                t = t.reshape(-1, 1)
            return .2*torch.tanh(x+t)-.3*x
    x = noise_panel(37, 8, 19).to(device)
    field = Counted()
    state, v, base = route_prefix(field, x, t1, chunk)
    observations = context_signals(state, v, t1, base).cpu().numpy()
    design, dims, mean, std, pairs = design_matrix(observations, 'extended')
    coefficient = np.random.default_rng(31).normal(size=(design.shape[1], len(ROUTES)))
    method = {'kind': 'router', 'nfe': 6, 't1': t1, 'shortlist': list(range(len(ROUTES))),
              'dims': dims, 'mean': mean.tolist(), 'std': std.tolist(), 'quadratic_pairs': pairs,
              'feature_mode': 'context', 'weight': coefficient.tolist(), 'bias': [0.]*len(ROUTES),
              'assignment': 'argmax', 'shift': 0}
    expected = (design@coefficient).argmax(1)
    field.calls = 0
    y, selected = routed_sample(field, x, method, chunk)
    np.testing.assert_array_equal(expected, selected.cpu().numpy())
    assert field.calls == 6*len(x) and y.shape == x.shape
    return True


def design_matrix(observations, mode, mean=None, std=None):
    dims = list(range(observations.shape[1] if mode == 'extended' else len(SIGNALS)))
    x = observations[:, dims].astype(np.float64)
    if mean is None:
        mean = x.mean(0)
        std = np.maximum(x.std(0), 1e-5)
    x = np.clip((x-mean)/std, -4., 4.)
    pairs = list(combinations_with_replacement(range(len(SIGNALS)), 2)) if mode != 'linear' else []
    if pairs:
        ij = np.asarray(pairs)
        x = np.concatenate([x, x[:, ij[:, 0]]*x[:, ij[:, 1]]], axis=1)
    return x, dims, mean, std, [list(pair) for pair in pairs]


def hard_mixed_score(metric, f5, routes, obs, method, fraction, batch, seeds):
    values = []
    for seed in seeds:
        labels = assign([1-fraction, fraction], len(obs), seed)
        ids = np.flatnonzero(labels)
        chosen = panel_assign(method, obs[ids], batch)
        combined = f5.copy()
        combined[ids] = routes[chosen, ids]
        values.append(float(metric(combined)))
    return float(np.mean(values))


def train_router(model, train_obs, select_obs, select5, select_routes, metric, original, fraction, batch):
    current = panel_assign(original, train_obs, batch)
    old_score = hard_mixed_score(metric, select5, select_routes, select_obs, original, fraction, batch, SELECT_ASSIGN)
    snapshots = []
    best = None
    # The small regressors approximate FID directional substitution costs for the MIXED distribution.
    for iteration in range(3):
        fid, target, clipped = model.gradient(current, fraction)
        candidates = []
        for mode, ridge in (('linear', .1), ('quadratic', .25), ('extended', .5), ('extended', 2.)):
            x, dims, mean, std, pairs = design_matrix(train_obs, mode)
            x_mean, y_mean = x.mean(0), target.mean(0)
            centered = x-x_mean
            coefficient = np.linalg.solve(centered.T@centered+ridge*len(x)*np.eye(x.shape[1]),
                                          centered.T@(target-y_mean))
            bias = y_mean-x_mean@coefficient
            method = {'name': 'context_router', 'kind': 'router', 'nfe': 6, 't1': original['t1'],
                      'shortlist': list(range(len(ROUTES))), 'dims': dims,
                      'mean': mean.tolist(), 'std': std.tolist(), 'quadratic_pairs': pairs,
                      'feature_mode': 'context' if mode == 'extended' else 'base',
                      'weight': (-coefficient).tolist(), 'bias': (-bias).tolist(),
                      'assignment': 'argmax', 'shift': 0}
            score = hard_mixed_score(metric, select5, select_routes, select_obs, method, fraction, batch, SELECT_ASSIGN)
            record = {'iteration': iteration, 'mode': mode, 'ridge': ridge, 'selection_fid': score,
                      'linearization_fid': fid, 'clipped_eigenvalues': clipped}
            snapshots.append(record)
            candidates.append((score, method, record))
        winner = min(candidates, key=lambda row: row[0])
        if best is None or winner[0] < best[0]:
            best = winner
        current = panel_assign(winner[1], train_obs, batch)
        log(f'Context {5+fraction:g} iteration {iteration}: select FID {winner[0]:.5f}; old {old_score:.5f}')
    return {'method': best[1], 'winner': best[2], 'old_selection_fid': old_score, 'candidates': snapshots}


def calibrate_context(output, args, cfg, protocol, checkpoint, fixed, router, field, feature, metric, device, n):
    path = output/'context_selection.json'
    if path.exists():
        return read_json(path)
    # Route counterfactuals and the 5-NFE component must use identical noise panels.
    train_routes, train_obs = load_route_panel(output, args, cfg, protocol, checkpoint, router, field, feature, device, n, 0)
    select_routes, select_obs = load_route_panel(output, args, cfg, protocol, checkpoint, router, field, feature, device, n, 1)
    f5 = []
    for index, seed in enumerate(ROUTE_SEEDS):
        values, _ = collect_solvers(output/f'context_fixed5_{index}', field, feature, metric, device, cfg, [fixed[0]], n, seed)
        f5.append(values[0])
    objective = ContextObjective(f5[0], train_routes, metric, device)
    result = []
    for budget in BUDGETS:
        saved = output/f'context_{budget:g}_training.json'
        if saved.exists():
            record = read_json(saved)
        else:
            record = train_router(objective, train_obs, select_obs, f5[1], select_routes, metric, router,
                                  budget-5, cfg['fid_batch'])
            atomic_json(saved, record)
        result.append({'budget': budget, **record})
    atomic_json(path, result)
    return result


def calibrate_fixed(output, args, prior, fixed, old, field, feature, metric, device, cfg, n):
    path = output/'fixed_selection.json'
    if path.exists():
        return read_json(path)
    train = fixed_cache(output, args, prior, fixed, field, feature, device, cfg, n, 0)
    select = fixed_cache(output, args, prior, fixed, field, feature, device, cfg, n, 1)
    costs = np.asarray([m['nfe'] for m in fixed], dtype=np.float64)
    model = MixtureMoments(train, metric)
    result = []
    for b in BUDGETS:
        start = prior_weights(old, b)
        candidates = [('prior', start)]
        optimized = None
        if b not in old:
            opt = minimize(model.objective, start, jac=True, method='SLSQP',
                           bounds=[(0., 1.)]*len(costs),
                           constraints=[{'type': 'eq', 'fun': lambda w: w.sum()-1,
                                         'jac': lambda w: np.ones_like(w)},
                                        {'type': 'eq', 'fun': lambda w: b-w@costs,
                                         'jac': lambda w: -costs}], options={'maxiter': 20, 'ftol': 1e-6})
            candidates.append(('optimized', opt.x))
            optimized = bool(opt.success)
        for i in range(1, len(fixed)):
            w = np.zeros(len(fixed)); w[i] = (b-5)/(costs[i]-5); w[0] = 1-w[i]
            candidates.append((fixed[i]['name'], w))
        rows = []
        for name, weights in candidates:
            if min(weights) < -1e-7 or abs(weights.sum()-1) > 1e-6 or abs(weights@costs-b) > 1e-6:
                continue
            w = np.maximum(weights, 0.); w[w < 1e-10] = 0.; w /= w.sum()
            values = []
            for seed in SELECT_ASSIGN:
                labels = assign(w, select.shape[1], seed)
                values.append(float(metric(select[labels, np.arange(len(labels))])))
            rows.append({'name': name, 'weights': w.tolist(), 'fid': float(np.mean(values))})
        best = min(rows, key=lambda r: r['fid'])
        pair = min((r for r in rows if r['name'] not in ('prior', 'optimized')), key=lambda r: r['fid'])
        result.append({'budget': b, 'best': best, 'pair': pair, 'candidates': rows, 'optimizer_success': optimized})
        log(f'Fixed {b:g}: best selection FID {best["fid"]:.5f}, best two-group FID {pair["fid"]:.5f}')
    atomic_json(path, result)
    return result


def assembled_policies(old_methods, matched, context, fixed_selection, extra_baselines):
    methods = [*old_methods]
    for row in context:
        for shift, name in ((0, 'context'), (1, 'context_shuffled')):
            methods.append(dict(row['method'], name=f'{name}_{row["budget"]:g}_6', shift=shift))
    total = len(methods)
    def pad(p):
        return dict(p, weights=[*p['weights'], *([0.]*(total-len(p['weights'])))])
    policies = [pad(p) for p in [*matched, *extra_baselines]]
    fixed_count = len(old_methods)-2
    for row in fixed_selection:
        b = row['budget']
        for key, title, family in (('best', 'fixed_mix', 'fixed_mixture'), ('pair', 'fixed_two', 'fixed_pair')):
            w = [*row[key]['weights'], *([0.]*(total-fixed_count))]
            # Reuse exactly matching frozen controls instead of regenerating them.
            if any(abs(p['budget']-b) < 1e-8 and np.allclose(w, p['weights'], rtol=0, atol=1e-9) for p in policies):
                continue
            policies.append(make_policy(f'{title}_{b:g}', b, np.arange(total), w, total, family))
    for i, row in enumerate(context):
        b = row['budget']; fraction = b-5
        if b != 5.5:
            policies.append(make_policy(f'old_router_{b:g}', b, [0, fixed_count], [1-fraction, fraction],
                                        total, 'old_router', fraction))
        for j, family in enumerate(('context', 'context_shuffled')):
            policies.append(make_policy(f'{family}_{b:g}', b, [0, len(old_methods)+2*i+j],
                                        [1-fraction, fraction], total, family, fraction))
    return methods, policies


def fixed_family(row):
    return row['family'] in ('fixed', 'fixed_mixture', 'fixed_pair')


def full_selection(pilot, policies, matched_names):
    by = {r['name']: r for r in pilot}
    matched = select_confirmation([r for r in pilot if r['name'] in matched_names],
                                  [p for p in policies if p['name'] in matched_names])
    fixed = [r for r in pilot if fixed_family(r)]
    contexts = [r for r in pilot if r['family'] == 'context']
    target = min(r['fid'] for r in fixed if r['budget'] == 5.5)
    candidates = [r for r in contexts if r['budget'] < 5.5]
    def gain(r):
        best = min(x['fid'] for x in fixed if abs(x['budget']-r['budget']) < 1e-9)
        return best-r['fid']
    close = [r for r in candidates if r['fid'] <= target+.1]
    primary = min(close, key=lambda r: (r['budget'], r['fid'])) if close else max(candidates, key=gain)
    def potential(r):
        feasible = [x for x in fixed if x['fid'] <= r['fid']+.05]
        return 1-r['realized_average_nfe']/min(x['realized_average_nfe'] for x in feasible) if feasible else 0.
    extra = max(contexts, key=lambda r: (potential(r), gain(r)))
    chosen = list(dict.fromkeys(['context_5.5', primary['name'], extra['name']]))
    names = set(matched['names'])
    # Freeze the best fixed FID policy at every tested budget, and also keep a close two-group
    # competitor when distinct. The explicit v8.5 controls remain included.
    for budget in sorted({r['budget'] for r in fixed}):
        peers = [r for r in fixed if abs(r['budget']-budget) < 1e-9]
        winner = min(peers, key=lambda r: r['fid'])
        names.add(winner['name'])
        pairs = [r for r in peers if r['family'] == 'fixed_pair']
        if pairs:
            best_pair = min(pairs, key=lambda r: r['fid'])
            if best_pair['fid'] <= winner['fid']+.1:
                names.add(best_pair['name'])
    for name in chosen:
        names.update([name, name.replace('context_', 'context_shuffled_'),
                      'hybrid_5.5' if name == 'context_5.5' else name.replace('context_', 'old_router_')])
    return {'names': [p['name'] for p in policies if p['name'] in names], 'contexts': chosen,
            'matched': matched, 'pilot_fixed_5.5_target': target}


def context_comparisons(output, phase, rows, paired=None):
    paired = paired or {}
    fixed = [r for r in rows if fixed_family(r)]
    by = {r['name']: r for r in rows}
    ablations, matches = [], []
    for a in (r for r in rows if r['family'] == 'context'):
        b = min((r for r in fixed if abs(r['budget']-a['budget']) < 1e-9), key=lambda r: r['fid'])
        s = by.get(a['name'].replace('context_', 'context_shuffled_'))
        old = by.get('hybrid_5.5' if a['name'] == 'context_5.5' else a['name'].replace('context_', 'old_router_'))
        ablations.append({'name': a['name'], 'nfe': a['realized_average_nfe'], 'fid': a['fid'],
                          'fixed_reference': b['name'], 'fixed_fid': b['fid'], 'old_router_fid': old['fid'] if old else None,
                          'shuffled_fid': s['fid'] if s else None, 'gain_vs_fixed': b['fid']-a['fid'],
                          'gain_vs_old_router': old['fid']-a['fid'] if old else None,
                          'gain_vs_shuffle': s['fid']-a['fid'] if s else None})
        for tol in TOLERANCES:
            eligible = [r for r in fixed if r['fid'] <= a['fid']+tol+1e-12]
            fastest = min(eligible, key=lambda r: r['generation_ms_per_image']) if eligible else None
            lowest = min(eligible, key=lambda r: r['realized_average_nfe']) if eligible else None
            large = [(r, paired[(a['name'], r['name'])]) for r in eligible if (a['name'], r['name']) in paired]
            p_ref, p_stats = min(large, key=lambda t: t[1]['median_reduction_pct']) if large else (None, {})
            matches.append({'candidate': a['name'], 'candidate_fid': a['fid'], 'candidate_nfe': a['realized_average_nfe'],
                            'tolerance': tol, 'lowest_nfe_ref': lowest['name'] if lowest else None,
                            'lowest_nfe_ref_fid': lowest['fid'] if lowest else None,
                            'lowest_reference_nfe': lowest['realized_average_nfe'] if lowest else None,
                            'nfe_reduction_pct': 100*(1-a['realized_average_nfe']/lowest['realized_average_nfe']) if lowest else None,
                            'fastest_grouped_ref': fastest['name'] if fastest else None,
                            'fastest_grouped_ref_fid': fastest['fid'] if fastest else None,
                            'grouped_reduction_pct': 100*(1-a['generation_ms_per_image']/fastest['generation_ms_per_image']) if fastest else None,
                            'fastest_paired_ref': p_ref['name'] if p_ref else None,
                            'fastest_paired_ref_fid': p_ref['fid'] if p_ref else None,
                            'paired_4096_reduction_pct': p_stats.get('median_reduction_pct'),
                            'paired_positive_blocks': p_stats.get('positive_blocks'),
                            'paired_blocks': p_stats.get('blocks'), 'paired_eligible_count': len(large),
                            'eligible_count': len(eligible)})
    write_csv(output/f'{phase}_context_ablations.csv', ablations)
    write_csv(output/f'{phase}_context_quality_match.csv', matches)
    targets = []
    contexts = [r for r in rows if r['family'] == 'context']
    # Complement candidate-relative thresholds with fixed-reference FID targets.
    for budget in sorted({r['budget'] for r in fixed}):
        anchor = min((r for r in fixed if r['budget'] == budget), key=lambda r: r['fid'])
        for tol in (0., .05, .1, .2):
            target = anchor['fid']+tol
            available = [r for r in fixed if r['fid'] <= target+1e-12]
            reference = min(available, key=lambda r: (r['realized_average_nfe'], r['generation_ms_per_image']))
            feasible = [r for r in contexts if r['fid'] <= target+1e-12]
            candidate = min(feasible, key=lambda r: (r['realized_average_nfe'], r['generation_ms_per_image'])) if feasible else None
            timing = paired.get((candidate['name'], reference['name']), {}) if candidate else {}
            targets.append({'anchor': anchor['name'], 'anchor_budget': budget, 'tolerance': tol,
                            'target_fid': target, 'fixed_reference': reference['name'], 'fixed_fid': reference['fid'],
                            'fixed_nfe': reference['realized_average_nfe'],
                            'candidate': candidate['name'] if candidate else None,
                            'candidate_fid': candidate['fid'] if candidate else None,
                            'candidate_nfe': candidate['realized_average_nfe'] if candidate else None,
                            'nfe_reduction_pct': 100*(1-candidate['realized_average_nfe']/reference['realized_average_nfe']) if candidate else None,
                            'grouped_reduction_pct': 100*(1-candidate['generation_ms_per_image']/reference['generation_ms_per_image']) if candidate else None,
                            'paired_4096_reduction_pct': timing.get('median_reduction_pct')})
    write_csv(output/f'{phase}_fixed_target_match.csv', targets)


def pack(output):
    target = output/'fm-midpoint-context-mixture-results.zip'
    temporary = target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.csv'):
                z.write(path, path.relative_to(output).as_posix())
    temporary.replace(target)
    log(f'RESULTS_READY {target}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'smoke'))
    parser.add_argument('--baseline', type=Path, default=Path('fm-v4-pilot/fm-v4-results.zip'))
    parser.add_argument('--frontier', type=Path, default=Path('fm-midpoint-frontier/fm-midpoint-frontier-results.zip'))
    parser.add_argument('--crossbudget', type=Path, default=Path('fm-midpoint-crossbudget/fm-midpoint-crossbudget-results.zip'))
    parser.add_argument('--budget-router', type=Path, default=Path('fm-midpoint-budget-router/fm-midpoint-budget-router-results.zip'))
    parser.add_argument('--hybrid', type=Path, default=Path('fm-midpoint-hybrid-mixture/fm-midpoint-hybrid-mixture-results.zip'))
    parser.add_argument('--route-cache', type=Path, default=Path('fm-midpoint-router'))
    parser.add_argument('--fixed-cache', type=Path, default=Path('fm-midpoint-budget-router'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('fm-checkpoints'))
    parser.add_argument('--fid-cache', type=Path, default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root', type=Path, default=Path('fm-checkpoints/cifar10'))
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--no-reuse', action='store_true')
    parser.add_argument('--pilot-only', action='store_true')
    args = parser.parse_args()
    smoke = args.stage == 'smoke'
    device = torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    cfg, protocol, checkpoint, fixed, router, shuffle, old, prior, sources = inputs(args, smoke)
    old_methods = [*fixed, router, shuffle]
    matched, sources = policies_from_previous(args, smoke, old_methods, old, sources)
    # Include the prior fixed frontier beyond v8.5's local 5.4--5.6 comparisons.
    extra = []
    if not smoke:
        with zipfile.ZipFile(args.hybrid) as z:
            original = json.loads(z.read('selection.json'))['baseline']
        extra = [p for p in original if p['budget'] in (5., 5.2, 5.7, 5.8, 5.9, 6.)]
    else:
        for b in (5.2, 5.7, 5.8):
            w = prior_weights(old, b)
            extra.append(make_policy(f'mix_{b:g}', b, np.arange(len(fixed)), w, len(old_methods), 'fixed_mixture'))
    n, pilot_n, full_n = (64, 80, 100) if smoke else (4096, 10000, 50000)
    sizes = (16, 32, 64, 128) if smoke else (128, 512, 2048, 4096)
    blocks = (2, 2, 2, 2) if smoke else (8, 8, 4, 4)
    output = args.out or Path('fm-midpoint-context-mixture-smoke' if smoke else 'fm-midpoint-context-mixture')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = False
    freeze(output/'config.json', {'version': VERSION, 'sources': sources, 'checkpoint': checkpoint,
           'fid_protocol': protocol, 'old_methods': old_methods, 'budgets': list(BUDGETS),
           'route_seeds': list(ROUTE_SEEDS), 'fixed_seeds': list(FIXED_SEEDS),
           'evaluation_seeds': [PILOT_SEED, FULL_SEED, TIMING_SEED], 'n': n, 'pilot_n': pilot_n, 'full_n': full_n,
           'sizes': list(sizes), 'timing_blocks': list(blocks),
           'runtime': {'torch': str(torch.__version__), 'device': str(device), 'dtype': cfg['dtype'],
                       'chunk': cfg['chunk'], 'fid_batch': cfg['fid_batch'],
                       'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}})
    field, feature, metric = rig(cfg, protocol, checkpoint, args, device)
    if smoke:
        original_field = field
        field = lambda x, t: original_field(x, t.reshape(-1, 1) if torch.is_tensor(t) else t)
    checks = selfcheck(field, device, router, shuffle, cfg)
    checks['context_fid_directional_gradient'] = check_context_gradient()
    checks['extended_selector_and_six_nfe'] = check_extended_sampler(device, router['t1'], cfg['chunk'])
    atomic_json(output/'self_check.json', checks)
    atomic_json(output/'status.json', {'stage': 'calibration', 'smoke': smoke})
    context = calibrate_context(output, args, cfg, protocol, checkpoint, fixed, router, field, feature, metric, device, n)
    fixed_selection = calibrate_fixed(output, args, prior, fixed, old, field, feature, metric, device, cfg, n)
    methods, policies = assembled_policies(old_methods, matched, context, fixed_selection, extra)
    freeze(output/'policies.json', {'methods': methods, 'policies': policies})
    write_csv(output/'batch_launches.csv', launches(policies, methods, [*sizes, full_n], cfg['chunk']))
    by = {p['name']: p for p in policies}
    matched_names = {p['name'] for p in matched}
    atomic_json(output/'status.json', {'stage': 'pilot', 'smoke': smoke})
    pilot_policies = [p for p in policies if p['family'] not in ('old_router', 'context_shuffled')]
    pilot = evaluate(output, 'pilot', pilot_policies, field, feature, metric, device, cfg, methods, pilot_n, PILOT_SEED, PILOT_ASSIGN)
    context_comparisons(output, 'pilot', pilot)
    matched_dir = output/'matched_two_group'
    matched_dir.mkdir(exist_ok=True)
    matched_summary(matched_dir, 'pilot', [r for r in pilot if r['name'] in matched_names])
    selection = full_selection(pilot, policies, matched_names)
    freeze(output/'full_selection.json', selection)
    if args.pilot_only:
        atomic_json(output/'status.json', {'stage': 'complete_pilot_only', 'smoke': smoke, **selection})
        pack(output)
        return
    atomic_json(output/'status.json', {'stage': 'full', 'smoke': smoke, **selection})
    full = evaluate(output, 'full', [by[name] for name in selection['names']], field, feature, metric, device,
                    cfg, methods, full_n, FULL_SEED, FULL_ASSIGN)
    full_by = {r['name']: r for r in full}

    def sampler(field, x, methods, policy, labels, chunk):
        return grouped_sample(field, x, methods, policy, labels, chunk, cfg['fid_batch'])

    def pair(a, b, size, count):
        result = timed_pair(output, by[a], by[b], field, methods, cfg, device, size, count,
                            f'request_{size}', sampler=sampler, seed=TIMING_SEED+size)['summary']
        report_timing(output)
        return result

    # Complete the exact v8.5 comparison, sharing all generated baselines with the new stage.
    matched_full = selection['matched']['names']
    extra_sizes = {selection['matched']['best_fixed6_pair'], 'mix_5.5', 'shuffled_5.5'}
    timing = {}
    for size, count in zip(sizes[:3], blocks[:3]):
        for b in matched_full:
            if b == 'hybrid_5.5' or (size != sizes[1] and b not in extra_sizes):
                continue
            result = pair('hybrid_5.5', b, size, count)
            if size == sizes[1]:
                timing[b] = result
    matched_summary(matched_dir, 'full', [full_by[name] for name in matched_full], timing)

    # Long-request paired timing for the fastest observed grouped and cheapest NFE references.
    paired = {}
    fixed_rows = [r for r in full if fixed_family(r)]
    for name in selection['contexts']:
        a = full_by[name]
        reference_names = set()
        for tol in TOLERANCES:
            eligible = [r for r in fixed_rows if r['fid'] <= a['fid']+tol+1e-12]
            if eligible:
                reference_names.add(min(eligible, key=lambda r: r['generation_ms_per_image'])['name'])
                reference_names.add(min(eligible, key=lambda r: (r['realized_average_nfe'], r['generation_ms_per_image']))['name'])
        # The same-budget best and sample-trajectory ablations are useful even if accuracy fails.
        reference_names.add(min((r for r in fixed_rows if abs(r['budget']-a['budget']) < 1e-9), key=lambda r: r['fid'])['name'])
        for ref in sorted(reference_names):
            pair(name, ref, sizes[1], blocks[1])
            paired[name, ref] = pair(name, ref, sizes[3], blocks[3])
        for ref in (name.replace('context_', 'context_shuffled_'),
                    'hybrid_5.5' if name == 'context_5.5' else name.replace('context_', 'old_router_')):
            pair(name, ref, sizes[1], blocks[1])
    context_comparisons(output, 'full', full, paired)
    atomic_json(output/'status.json', {'stage': 'complete_full', 'smoke': smoke, **selection})
    pack(output)


if __name__ == '__main__':
    main()
