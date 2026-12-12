"""Measure missing Midpoint baselines and test FID-based grid selection."""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import torch

from calibration import method_spec
from quality import backend, fake_backend, fid_job, sha
from reporting import write_csv, write_json


SCREEN_SEED = 202653
CONFIRM_SEED = 202654
FULL_CONFIRM_SEED = 202655


def log(message):
    print(dt.datetime.now().strftime('%H:%M:%S'), message, flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_json(path, value):
    temp = path.with_suffix('.json.tmp')
    write_json(temp, value)
    os.replace(temp, path)


def freeze(path, value):
    if not path.exists():
        atomic_json(path, value)
    elif read_json(path) != value:
        raise ValueError(f'{path} differs from this run. Use the original inputs or a new --out.')


def schedule_id(method):
    grid = np.asarray(method['grid'], dtype='<f8')
    return hashlib.sha256(method['solver'].encode() + grid.tobytes()).hexdigest()[:24]


def load_baseline(path):
    with zipfile.ZipFile(path) as source:
        cfg = json.loads(source.read('config.json'))
        protocol = json.loads(source.read('fid_protocol.json'))
        if cfg['version'] != 'fm-v4.0' or len(cfg['models']) != 1 or len(cfg['seeds']) != 1:
            raise ValueError('Use a v4 results ZIP with one model and one calibration seed.')
        model, seed = cfg['models'][0], cfg['seeds'][0]
        directory = f'{model}_{seed}'
        calibration = json.loads(source.read(f'{directory}/calibration.json'))
        checkpoint = json.loads(source.read(f'{directory}/checkpoint.json'))
        metrics = list(csv.DictReader(io.StringIO(source.read('metrics.csv').decode('utf-8'))))
    return cfg, protocol, checkpoint, {c['budget']: c['methods'] for c in calibration['cases']}, metrics


def screen_candidates(methods, budget):
    original = methods[budget]
    candidates = [original[name] for name in ('uniform_euler', 'uniform_midpoint', 'v3_rerank')]
    for solver, exponents in [('euler', (.65, .8, 1.25)), ('midpoint', (.8, 1.25))]:
        steps = budget if solver == 'euler' else budget // 2
        for exponent in exponents:
            grid = np.linspace(0, 1, steps + 1)**exponent
            candidates.append(method_spec(f'{solver}_power_{exponent:g}', solver, grid, 0, 0.))
    return candidates


def eval_cached(directory, field, feature, distance, method, device, cfg, seed):
    sid = schedule_id(method)
    path = directory / f'{sid}.json'
    if path.exists():
        result = read_json(path)
        log(f'Reused {method["name"]} ({method["nfe"]} NFE)')
    else:
        log(f'Evaluating {method["name"]} ({method["nfe"]} NFE)')
        result = fid_job(field, feature, distance, method, device, cfg, seed, log)
        atomic_json(path, result)
    return {'name': method['name'], 'solver': method['solver'], 'nfe': method['nfe'],
            'schedule_id': sid, **result}


def rig(cfg, previous_protocol, checkpoint, args, device):
    if cfg['mode'] == 'smoke':
        class SyntheticField:
            def __call__(self, x, t):
                return .22 * torch.tanh(x * (1 + t)) + .65 * torch.sin(x * .4 + 2.7 * t) - .11 * x * t

        field = SyntheticField()
        feature, distance, protocol = fake_backend(device)
    else:
        from image_model import acquire, file_sha256, ImageField, load_ema

        path = acquire(cfg['models'][0], args.checkpoint_dir, not args.no_download, log)
        if file_sha256(path) != checkpoint['checkpoint_sha256']:
            raise ValueError(f'Checkpoint hash differs from the v4 run: {path}')
        field = ImageField(load_ema(path, device), cfg['dtype'])
        local = previous_protocol['stats_source'] == 'local_torchvision_cifar10_train_50000'
        feature, distance, protocol = backend(args.fid_cache, device, not args.no_download,
                                              log, local, args.cifar_root, cfg['fid_batch'])
    if protocol != previous_protocol:
        raise ValueError('FID assets or evaluation protocol differ from the v4 run.')
    return field, feature, distance


def pack(directory):
    target = directory / 'fm-v4-followup-results.zip'
    temp = directory / 'fm-v4-followup-results.zip.tmp'
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as result:
        result.write(directory / 'baseline.json', 'baseline.json')
        stages = [directory / 'midpoint', directory / 'screen', *directory.glob('confirm_*')]
        for stage in stages:
            for entry in sorted(stage.rglob('*')):
                if entry.is_file() and entry.suffix in {'.json', '.csv'}:
                    result.write(entry, entry.relative_to(directory))
    os.replace(temp, target)
    log(f'RESULTS_READY {target.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['midpoint', 'screen', 'confirm'])
    parser.add_argument('--baseline', required=True, type=Path, help='Original fm-v4-results.zip')
    parser.add_argument('--out', type=Path, default=Path('fm-v4-followup'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('fm-checkpoints'))
    parser.add_argument('--fid-cache', type=Path, default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root', type=Path, default=Path('fm-checkpoints/cifar10'))
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--fid-n', type=int, help='Screen or confirm sample count. Midpoint uses the original v4 panel.')
    args = parser.parse_args()
    baseline, protocol, checkpoint, methods, metrics = load_baseline(args.baseline)
    original_seeds = baseline['fid_seeds']
    if set(original_seeds) & {SCREEN_SEED, CONFIRM_SEED, FULL_CONFIRM_SEED}:
        raise ValueError('The fixed screening and confirmation seeds must be distinct from the v4 FID seeds.')
    device = torch.device(args.device)
    torch.set_num_threads(baseline['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = False
    if str(torch.__version__) != baseline['torch']:
        log(f'PyTorch differs from v4 ({baseline["torch"]} vs {torch.__version__}). Use the original environment for same-seed replication.')

    smoke = baseline['mode'] == 'smoke'
    budget = 4 if smoke else 6
    args.out.mkdir(parents=True, exist_ok=True)
    freeze(args.out / 'baseline.json', {'sha256': sha(args.baseline), 'config': baseline,
                                         'checkpoint': checkpoint, 'fid_protocol': protocol})
    chosen = None
    if args.stage == 'midpoint':
        if args.fid_n is not None:
            parser.error('midpoint uses the original v4 sample count; omit --fid-n')
        candidates = [methods[k]['uniform_midpoint'] for k in sorted(methods)]
        seeds = original_seeds
        count = baseline['fid_n']
    elif args.stage == 'screen':
        candidates = screen_candidates(methods, budget)
        seeds = [SCREEN_SEED]
        count = args.fid_n if args.fid_n is not None else (24 if smoke else 5000)
    else:
        selection_path = args.out / 'screen' / 'selection.json'
        if not selection_path.exists():
            parser.error('Run screen first and reuse the same --out.')
        chosen = read_json(selection_path)['method']
        candidates = [{**chosen, 'name': 'screen_selected'}]
        for k in ([budget] if smoke else [6, 8]):
            candidates.extend(methods[k][name] for name in ('uniform_euler', 'uniform_midpoint', 'v3_rerank'))
        count = args.fid_n if args.fid_n is not None else (40 if smoke else 10000)
        seeds = [FULL_CONFIRM_SEED if count >= 50000 else CONFIRM_SEED]
    if count < 2:
        parser.error('--fid-n must be at least 2')

    stage_dir = args.out / args.stage
    if args.stage == 'confirm':
        stage_dir = args.out / f'confirm_{count}'
    stage_dir.mkdir(exist_ok=True)
    freeze(stage_dir / 'config.json', {'stage': args.stage, 'fid_n': count, 'seeds': seeds,
                                       'torch': str(torch.__version__), 'device': str(device),
                                       'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                                       'candidates': candidates})
    field, feature, distance = rig(baseline, protocol, checkpoint, args, device)
    cfg = {**baseline, 'fid_n': count}
    rows = []
    for seed in seeds:
        cache = stage_dir / str(seed)
        cache.mkdir(exist_ok=True)
        for method in candidates:
            rows.append(eval_cached(cache, field, feature, distance, method, device, cfg, seed))
    write_csv(stage_dir / 'metrics.csv', rows)
    if args.stage == 'midpoint':
        anchors = [r for r in metrics if r['method'] in {'uniform_euler', 'v3_rerank'} and r['fid']]
        write_csv(stage_dir / 'v4_anchors.csv', anchors)
    elif args.stage == 'screen':
        winner = min(rows, key=lambda row: row['fid'])
        selected = next(m for m in candidates if schedule_id(m) == winner['schedule_id'])
        atomic_json(stage_dir / 'selection.json', {'method': selected, 'screen_result': winner})
        log(f'Selected {selected["name"]} on screening FID {winner["fid"]:.4f}')
    pack(args.out)


if __name__ == '__main__':
    main()
