"""Official TorchCFM CIFAR-10 EMA model, no training needed."""
import os
import hashlib
import urllib.request
from pathlib import Path
import torch
from vendor_cfm.unet import UNetModelWrapper

RELEASE='https://github.com/atong01/conditional-flow-matching/releases/download/1.0.4/'
FILES={'otcfm':'otcfm_cifar10_weights_step_400000.pt', 'icfm':'cfm_cifar10_weights_step_400000.pt'}
SIZE=572470161


def architecture():
    return UNetModelWrapper(dim=(3,32,32), num_res_blocks=2, num_channels=128,
                            channel_mult=[1,2,2,2], num_heads=4, num_head_channels=64,
                            attention_resolutions='16', dropout=.1)


def acquire(name, directory, download, log):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    file=directory/FILES[name]
    url=RELEASE+FILES[name]
    if file.exists():
        if file.stat().st_size != SIZE:
            raise ValueError(f'{file} has {file.stat().st_size} bytes, expected {SIZE}. Verify/remove incomplete checkpoint. URL: {url}')
        return file
    if not download:
        raise FileNotFoundError(f'Put {url} at {file}')
    partial=file.with_suffix('.pt.part')
    log(f'Downloading {url} to {file}; ~546 MiB')
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'FM-interaction-study/3.0'})
        with urllib.request.urlopen(req,timeout=120) as src, partial.open('wb') as dst:
            count=0
            milestone=0
            while True:
                data=src.read(1024*1024)
                if not data: break
                dst.write(data); count+=len(data)
                if count-milestone>=64*1024**2:
                    log(f'  downloaded {count/1024**2:.0f} MiB'); milestone=count
        if partial.stat().st_size!=SIZE:
            raise IOError(f'Expected {SIZE} bytes, downloaded {partial.stat().st_size}')
        os.replace(partial,file)
    except Exception as exc:
        raise RuntimeError(f'Download failed: {exc}. Download manually from {url} to {file}, then re-run.') from exc
    return file


def load_ema(file, device):
    # Use the tensor-only restricted loader, and verify the full state strictly.
    ckpt=torch.load(file,map_location='cpu',weights_only=True)
    state=ckpt['ema_model']
    state={k.removeprefix('module.'):v for k,v in state.items()}
    model=architecture()
    model.load_state_dict(state,strict=True)
    del ckpt,state
    return model.to(device).eval()


class ImageField:
    def __init__(self, model, dtype='fp32'):
        self.model=model
        self.dtype=dtype

    def __call__(self, x, t):
        if torch.is_tensor(t):
            ts=t.to(device=x.device,dtype=torch.float32).reshape(-1)
            if ts.numel()!=len(x):
                raise ValueError('Expected one time per image in the batch.')
        else:
            ts=torch.full((len(x),),float(t),device=x.device,dtype=torch.float32)
        with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=self.dtype=='bf16'):
            v=self.model(ts,x.reshape(-1,3,32,32))
        return v.float().reshape(len(x),-1)


def file_sha256(file):
    h=hashlib.sha256()
    with open(file,'rb') as f:
        while True:
            buf=f.read(1024*1024)
            if not buf: break
            h.update(buf)
    return h.hexdigest()
