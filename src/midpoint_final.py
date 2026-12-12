"""Compare the locked v5 winners with 8-NFE uniform Midpoint on fresh noise."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from followup import atomic_json, freeze, load_baseline, log, read_json, rig, schedule_id
from midpoint_search import midpoint, smoke_run
from quality import fid_job, sha
from reporting import write_csv


FINAL_SEED = 202659
PANELS = 5


def frozen_experiment(baseline_path, v5_path):
    cfg, protocol, checkpoint, methods, _ = load_baseline(baseline_path)
    baseline_hash = sha(baseline_path)
    with zipfile.ZipFile(v5_path) as archive:
        v5 = json.loads(archive.read('config.json'))
        winners = json.loads(archive.read('winners.json'))
        if v5['version'] != 'midpoint-search-v5.0' or v5['sources']['v4_sha256'] != baseline_hash:
            raise ValueError('Use the v5 result archive from this v4 experiment.')
        if v5['checkpoint'] != checkpoint or v5['fid_protocol'] != protocol:
            raise ValueError('Checkpoint or FID protocol differs across result archives.')
        if FINAL_SEED in {*cfg['fid_seeds'], v5['probe_seed'], v5['screen_seed'], v5['confirm_seed']}:
            raise ValueError('The final noise seed overlaps a previous run.')
        candidates = []
        comparator = dict(methods[8]['uniform_midpoint'], name='uniform_midpoint_8')
        for branch in ('direct', 'interaction'):
            sid = winners[branch]['schedule_id']
            method = v5['pool'][sid]
            if method['nfe'] != 6 or method['solver'] != 'midpoint' or schedule_id(method) != sid:
                raise ValueError(f'Invalid frozen grid for {branch}.')
            candidates.append(dict(method, name=f'{branch}_selected_6'))
        candidates.append(comparator)
        for method in candidates:
            sid = schedule_id(method)
            prior = json.loads(archive.read(f'confirm_cache/{sid}.json'))
            if (prior['fid_n'] != v5['confirm_n'] or prior['fid_seed'] != v5['confirm_seed']
                    or not np.isfinite(prior['fid'])):
                raise ValueError(f'Incomplete v5 confirmation for {method["name"]}.')
    return cfg, protocol, checkpoint, candidates, {'v4_sha256': baseline_hash, 'v5_sha256': sha(v5_path)}


class PanelDistance:
    def __init__(self, distance):
        self.distance = distance
        self.panels = []

    def __call__(self, features):
        pooled = self.distance(features)
        self.panels = [float(self.distance(block)) for block in np.split(features, PANELS)]
        return pooled


def evaluate(method, output, field, feature, distance, device, cfg, *, seed=FINAL_SEED):
    sid = schedule_id(method)
    path = output / 'cache' / f'{sid}.json'
    if path.exists():
        row = read_json(path)
        log(f'Reused {method["name"]}')
    else:
        log(f'Evaluating {method["name"]}')
        panel_distance = PanelDistance(distance)
        row = fid_job(field, feature, panel_distance, method, device, cfg, seed, log)
        row['panel_fids'] = panel_distance.panels
        atomic_json(path, row)
    return {'name': method['name'], 'nfe': method['nfe'], 'schedule_id': sid, **row}


def report(output, rows, samples, *, archive_name='fm-midpoint-final-results.zip'):
    write_csv(output / 'metrics.csv', [{k: v for k, v in row.items() if k != 'panel_fids'} for row in rows])
    reference = rows[-1]
    comparisons = []
    for row in rows[:-1]:
        comparison = {
            'name': row['name'], 'fid_delta_vs_uniform_midpoint_8': row['fid'] - reference['fid'],
            'sampler_latency_reduction_pct': 100 * (1 - row['generation_ms_per_image'] /
                                                     reference['generation_ms_per_image']),
        }
        comparisons.append(comparison)
        log(f'{row["name"]}: FID {row["fid"]:.4f}; delta vs 8 NFE {comparison["fid_delta_vs_uniform_midpoint_8"]:+.4f}; '
            f'sampling time reduced by {comparison["sampler_latency_reduction_pct"]:.2f}%')
    write_csv(output / 'comparison.csv', comparisons)
    write_csv(output / 'panel_metrics.csv', [
        {'name': row['name'], 'panel': i + 1, 'images': samples // PANELS, 'fid': fid,
         'delta_vs_uniform_midpoint_8': fid - reference['panel_fids'][i]}
        for row in rows for i, fid in enumerate(row['panel_fids'])
    ])
    temp = output / f'.{archive_name}.tmp'
    result = output / archive_name
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in ('config.json', 'metrics.csv', 'comparison.csv', 'panel_metrics.csv'):
            archive.write(output / name, name)
        for path in sorted((output / 'cache').glob('*.json')):
            archive.write(path, path.relative_to(output))
    temp.replace(result)
    log(f'RESULTS_READY {result.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'smoke'))
    parser.add_argument('--baseline', type=Path, default=Path('fm-v4-pilot/fm-v4-results.zip'))
    parser.add_argument('--v5-results', type=Path, default=Path('fm-midpoint-search/fm-midpoint-search-results.zip'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('fm-checkpoints'))
    parser.add_argument('--fid-cache', type=Path, default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root', type=Path, default=Path('fm-checkpoints/cifar10'))
    parser.add_argument('--no-download', action='store_true')
    args = parser.parse_args()
    smoke = args.stage == 'smoke'
    if smoke:
        cfg, protocol, checkpoint, anchors, sources = smoke_run()
        candidates = [midpoint('direct_selected_6', [0, .37, .79, 1]),
                      midpoint('interaction_selected_6', [0, .34, .79, 1]), anchors[-1]]
    else:
        cfg, protocol, checkpoint, candidates, sources = frozen_experiment(args.baseline, args.v5_results)

    device = torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in the active Python environment.')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = False
    output = args.out or Path('fm-midpoint-final-smoke' if smoke else 'fm-midpoint-final')
    (output / 'cache').mkdir(parents=True, exist_ok=True)
    samples = 50 if smoke else 50000
    freeze(output / 'config.json', {
        'version': 'midpoint-final-v5.1', 'sources': sources, 'checkpoint': checkpoint,
        'fid_protocol': protocol, 'samples': samples, 'panels': PANELS, 'seed': FINAL_SEED,
        'candidates': candidates,
        'runtime': {'torch': str(torch.__version__), 'numpy': np.__version__, 'device': str(device),
                    'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                    'dtype': cfg['dtype'], 'fid_batch': cfg['fid_batch'], 'chunk': cfg['chunk'],
                    'warmup': cfg['warmup'], 'cpu_threads': cfg['cpu_threads']},
    })
    field, feature, distance = rig(cfg, protocol, checkpoint, args, device)
    eval_cfg = {**cfg, 'fid_n': samples}
    rows = [evaluate(method, output, field, feature, distance, device, eval_cfg) for method in candidates]
    report(output, rows, samples)


if __name__ == '__main__':
    main()
