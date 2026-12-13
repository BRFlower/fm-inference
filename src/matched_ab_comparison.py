"""Compare six-query OT-CFM solvers and five-query AB on paired held-out noise."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from followup import atomic_json, freeze, load_baseline, log, read_json, rig
from matched_ab import finish, prepare_prefix
from matched_ab_low_nfe import finish_ab_pair
from matched_ab_otcfm import noise_batches, score
from numerics import velocity
from quality import sha
from stage_point_study import archive_json, reference, write_csv
from study import sync


NOISE_SEED = 202781
PICTURE_SEED = 202782
LABELS = ("Euler6", "RK2-6", "RK2-6 AB grid", "AB2-6", "AB3-6", "AB2-5", "AB3-5")
COUNTS = (6, 6, 6, 6, 6, 5, 5)
RK_ROUTE, AB_ROUTE = 1, 14


def endpoints(field, noise, t1, routes, chunk):
    euler = noise
    for i in range(6):
        euler = euler + velocity(field, euler, i/6, chunk)/6
    prefix = prepare_prefix(field, noise, t1, chunk)
    rk = finish(field, prefix, t1, routes[RK_ROUTE], "rk2", chunk)
    matched = finish(field, prefix, t1, routes[AB_ROUTE], "rk2", chunk)
    ab2_5, ab2_6 = finish_ab_pair(field, prefix, t1, routes[AB_ROUTE], "ab2", chunk)
    ab3_5, ab3_6 = finish_ab_pair(field, prefix, t1, routes[AB_ROUTE], "ab3", chunk)
    return torch.stack((euler, rk, matched, ab2_6, ab3_6, ab2_5, ab3_5))


def picture_grid(path, pixels, ids):
    tile, label_w, height = 96, 58, 28
    width = 114
    canvas = Image.new("RGB", (label_w + width*len(LABELS), height + (tile + 7)*len(ids)), "white")
    draw = ImageDraw.Draw(canvas)
    for k, name in enumerate(LABELS):
        draw.text((label_w + k*width + 2, 8), name, fill="black")
    for row, idx in enumerate(ids):
        y = height + row*(tile + 7)
        draw.text((4, y + 40), f"#{idx}", fill="black")
        for k, pix in enumerate(pixels[:, row]):
            tile_image = Image.fromarray(pix).resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(tile_image, (label_w + k*width, y))
    canvas.save(path)


def fid_rows(path, features, metric, small=False):
    n = features.shape[1]
    panels = [("all", features)]
    if n >= 64 and not small:
        panels.extend((("first_half", features[:, :n//2]), ("second_half", features[:, n//2:])))
    rows = [dict(panel=panel, method=label, samples=data.shape[1], nfe=nfe, fid=score(f, metric))
            for panel, data in panels for f, label, nfe in zip(data, LABELS, COUNTS)]
    write_csv(path, rows)


def open_array(path, shape, dtype, resume):
    if resume:
        result = np.load(path, mmap_mode="r+")
        if result.shape != shape or result.dtype != np.dtype(dtype):
            raise ValueError(f"Incompatible saved array {path}")
        return result
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def image_panel(out, field, feature, metric, args, cfg, t1, routes, device):
    state_file = out/"image_progress.json"
    state = read_json(state_file) if state_file.exists() else dict(complete=0, seconds=0.)
    ids = sorted(np.random.default_rng(PICTURE_SEED).choice(args.samples, size=args.pictures, replace=False).tolist())
    features = open_array(out/"features.npy", (len(LABELS), args.samples, 2048), "float32", state["complete"])
    pixels = open_array(out/"pictures.npy", (len(LABELS), args.pictures, 32, 32, 3), "uint8", state["complete"])
    for offset, x in noise_batches(args.samples, args.batch, NOISE_SEED, device):
        if offset < state["complete"]:
            continue
        end = offset + len(x)
        started = time.perf_counter()
        y = endpoints(field, x, t1, routes, cfg["chunk"])
        if not torch.isfinite(y).all():
            raise FloatingPointError("Non-finite solver state")
        images = (y.reshape(len(LABELS), len(x), 3, 32, 32)*127.5 + 128).clamp(0, 255).to(torch.uint8)
        for i, value in enumerate(images):
            features[i, offset:end] = feature(value).float().cpu().numpy()
        for j, idx in enumerate(ids):
            if offset <= idx < end:
                pixels[:, j] = images[:, idx-offset].permute(0, 2, 3, 1).cpu().numpy()
        features.flush()
        pixels.flush()
        sync(device)
        state = dict(complete=end, seconds=state["seconds"] + time.perf_counter() - started)
        atomic_json(state_file, state)
        log(f"FID panel: {end}/{args.samples} paired images for each of {len(LABELS)} methods")
        if end in (32, 64, 128) and end < args.samples:
            fid_rows(out/f"fid_checkpoint_{end}.csv", features[:, :end], metric, small=True)
    fid_rows(out/"fid.csv", features, metric)
    picture_grid(out/"paired_images.png", pixels, ids)
    atomic_json(out/"picture_indices.json", ids)


def rms_panel(out, field, args, cfg, t1, routes, device):
    if not args.rms_samples:
        return
    path = out/"rms.csv"
    existing = []
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))
    if len(existing) % len(LABELS):
        raise ValueError("Incomplete paired RMS records")
    start_count = len(existing)//len(LABELS)
    rows = existing[:]
    for offset, x in noise_batches(args.rms_samples, args.batch, NOISE_SEED, device):
        if offset < start_count:
            continue
        y = endpoints(field, x, t1, routes, cfg["chunk"])
        low = reference(field, x, 0., 1., args.reference_steps//2)
        high = reference(field, x, 0., 1., args.reference_steps)
        errors_low = (y - low).square().mean(dim=-1).sqrt().cpu().numpy()
        errors_high = (y - high).square().mean(dim=-1).sqrt().cpu().numpy()
        shifts = (low - high).square().mean(dim=-1).sqrt().cpu().numpy()
        for j, shift in enumerate(shifts):
            for k, name in enumerate(LABELS):
                rows.append(dict(sample=offset + j, method=name, nfe=COUNTS[k], rms=float(errors_high[k, j]),
                                 rms_coarse=float(errors_low[k, j]), ref_rms_shift=float(shift)))
        temp = path.with_suffix(".tmp")
        write_csv(temp, rows)
        temp.replace(path)
        log(f"RMS panel: {offset + len(x)}/{args.rms_samples} paired reference solves")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--rms-samples", type=int, default=32)
    p.add_argument("--pictures", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--reference-steps", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("fm-checkpoints"))
    p.add_argument("--fid-cache", type=Path, default=Path("fm-checkpoints/fid"))
    p.add_argument("--cifar-root", type=Path, default=Path("fm-checkpoints/cifar10"))
    p.add_argument("--no-download", action="store_true")
    args = p.parse_args()
    if not (args.samples >= 2 and 0 <= args.rms_samples <= args.samples and 1 <= args.pictures <= args.samples
            and min(args.batch, args.threads) > 0 and args.reference_steps >= 4 and args.reference_steps % 2 == 0):
        p.error("Invalid panel dimensions or reference RK4 density")
    baseline = Path("results/fm-v4-results.zip")
    cfg, protocol, checkpoint, _, _ = load_baseline(baseline)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cfg["chunk"] = cfg["fid_batch"] = args.batch
    routes = archive_json("fm-midpoint-router-results.zip", "config.json")
    t1 = routes["t1"]
    args.out.mkdir(parents=True, exist_ok=True)
    freeze(args.out/"config.json", dict(version="matched-ab-comparison-v1", samples=args.samples, rms_samples=args.rms_samples,
           pictures=args.pictures, batch=args.batch, threads=args.threads, device=str(device), torch=str(torch.__version__),
           reference_steps=[args.reference_steps//2, args.reference_steps], checkpoint=checkpoint, protocol=protocol,
           baseline_sha256=sha(baseline), noise_seed=NOISE_SEED, picture_seed=PICTURE_SEED, t1=t1,
           rk_route=routes["routes"][RK_ROUTE], ab_route=routes["routes"][AB_ROUTE], methods=list(LABELS), nfe=list(COUNTS)))
    field, feature, metric = rig(cfg, protocol, checkpoint, args, device)
    image_panel(args.out, field, feature, metric, args, cfg, t1, routes["routes"], device)
    rms_panel(args.out, field, args, cfg, t1, routes["routes"], device)


if __name__ == "__main__":
    main()
