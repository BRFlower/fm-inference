"""CIFAR-10 FID using TorchCFM's legacy-TensorFlow CleanFID protocol."""
import hashlib
import os
import time
import urllib.request
from pathlib import Path
import importlib.metadata
import numpy as np
import torch
from scipy.linalg import eigh
from study import sync
from calibration import sample

INCEPTION_URL='https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt'
STATS_URL='https://www.cs.cmu.edu/~clean-fid/stats/cifar10_legacy_tensorflow_train_32.npz'


def ensure(url,directory,download,log):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    dest=directory/url.rsplit('/',1)[-1]
    if dest.exists() and dest.stat().st_size: return dest
    if not download: raise FileNotFoundError(f'Put {url} at {dest} (then rerun with --resume)')
    tmp=dest.with_suffix(dest.suffix+'.part')
    log(f'Downloading FID asset: {url} -> {dest}')
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'FM-schedule-study-v4'})
        with urllib.request.urlopen(req,timeout=180) as src, tmp.open('wb') as out:
            while True:
                block=src.read(1024*1024)
                if not block: break
                out.write(block)
        if not tmp.stat().st_size: raise IOError('Empty download')
        os.replace(tmp,dest)
    except Exception as e:
        raise RuntimeError(f'Cannot download {url}: {e}. Manually download to {dest}, then rerun with --resume.') from e
    return dest


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while chunk:=f.read(1024*1024): h.update(chunk)
    return h.hexdigest()


class Distance:
    """Gaussian Fréchet distance, using the symmetric PSD form of the trace term."""
    def __init__(self,mu,cov):
        self.mu=np.asarray(mu,dtype=np.float64); cov=np.asarray(cov,dtype=np.float64)
        if self.mu.ndim!=1 or cov.shape!=(len(self.mu),len(self.mu)) or not np.isfinite(cov).all() or not np.isfinite(self.mu).all():
            raise ValueError('Invalid real moments')
        cov=(cov+cov.T)/2
        e,v=eigh(cov,check_finite=False)
        if e.min() < -max(1.,abs(e).max())*1e-7: raise ValueError('Reference covariance is not PSD')
        self.sqrt=(v*np.sqrt(np.maximum(e,0.)))@v.T
        self.trace=float(np.trace(cov))

    def moments_distance(self,mu,cov):
        cov=np.asarray(cov,dtype=np.float64); mu=np.asarray(mu,dtype=np.float64)
        if cov.shape!=self.sqrt.shape or mu.shape!=self.mu.shape or not np.isfinite(cov).all() or not np.isfinite(mu).all():
            raise ValueError('Invalid generated moments')
        cov=(cov+cov.T)/2; scaled=self.sqrt@cov@self.sqrt; scaled=(scaled+scaled.T)/2
        e=eigh(scaled,eigvals_only=True,check_finite=False)
        if e.min() < -max(1.,abs(e).max())*1e-7: raise ValueError('Unexpected negative covariance product eigenvalue')
        cross=float(np.sqrt(np.maximum(e,0.)).sum())
        val=float(np.sum((mu-self.mu)**2)+np.trace(cov)+self.trace-2*cross)
        if val < -max(1.,self.trace)*1e-6: raise ValueError(f'Negative Fréchet distance {val}')
        return max(0.,val)

    def __call__(self,features):
        features=np.asarray(features)
        if features.ndim!=2 or len(features)<2: raise ValueError('Need at least two feature vectors')
        return self.moments_distance(features.mean(axis=0,dtype=np.float64),np.cov(features,rowvar=False))


@torch.inference_mode()
def local_statistics(model,directory,data_root,device,download,batch,log):
    """Explicit fallback if the reference stats host is unreachable; never silently mix protocols."""
    path=Path(directory)/'cifar10_legacy_tensorflow_train_32_local.npz'
    if path.exists(): return path
    from torchvision.datasets import CIFAR10
    data=CIFAR10(str(data_root),train=True,download=download).data
    if data.shape!=(50000,32,32,3) or data.dtype!=np.uint8: raise ValueError('Expected the official 50k CIFAR-10 train split')
    log('Computing local CIFAR-10 train Inception statistics (50,000 real images)...')
    feats=[]
    for i in range(0,len(data),batch):
        x=torch.from_numpy(np.ascontiguousarray(data[i:i+batch].transpose(0,3,1,2))).to(device)
        feats.append(model(x).detach().float().cpu().numpy())
        if i//batch%100==0:log(f'  real statistics: {min(i+batch,len(data))}/{len(data)}')
    f=np.concatenate(feats);del feats
    tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb') as out: np.savez_compressed(out,mu=f.mean(axis=0,dtype=np.float64),sigma=np.cov(f,rowvar=False))
    os.replace(tmp,path);return path


def backend(directory,device,download,log,build_real=False,data_root='fm-checkpoints/cifar10',batch=32):
    try:
        from cleanfid.inception_torchscript import InceptionV3W
        ver=importlib.metadata.version('clean-fid')
    except ImportError as exc:
        raise RuntimeError('FID requires CleanFID 0.1.35 (bundled in the zip) and its runtime dependencies, including requests, NumPy, SciPy, and PyTorch. Preserve the existing CUDA PyTorch.') from exc
    weights=ensure(INCEPTION_URL,directory,download,log)
    log('Loading legacy-TensorFlow CleanFID feature network and CIFAR-10 train moments...')
    # Exactly the same resize_inside=True model used by cleanfid's legacy_tensorflow mode.
    model=InceptionV3W(str(Path(directory).resolve()),download=False,resize_inside=True).to(device).eval()
    stats=local_statistics(model,directory,data_root,device,download,batch,log) if build_real else ensure(STATS_URL,directory,download,log)
    ref=np.load(stats,allow_pickle=False); mu=ref['mu']; sigma=ref['sigma']; ref.close()
    if mu.shape!=(2048,) or sigma.shape!=(2048,2048): raise ValueError('Expected CIFAR-10 Inception-2048 statistics')
    metric=Distance(mu,sigma)
    meta={'metric':'FID','clean_fid_version':ver,'mode':'legacy_tensorflow','dataset':'cifar10','split':'train','resolution':32,
          'feature_dim':2048,'pixel_conversion':'clip(x*127.5+128,0,255).uint8; identical to TorchCFM official evaluation',
          'distance_impl':'symmetric PSD eigendecomposition of Gaussian Frechet distance with unbiased sample covariance',
          'weights_url':INCEPTION_URL,'stats_url':None if build_real else STATS_URL,'weights_sha256':sha(weights),'stats_sha256':sha(stats),
          'stats_source':'local_torchvision_cifar10_train_50000' if build_real else 'official_cleanfid_reference'}
    return model,metric,meta


@torch.inference_mode()
def fid_job(field,feature,metric,method,device,cfg,seed,log,sampler=None):
    total=cfg['fid_n']; batch=cfg['fid_batch']; chunk=cfg['chunk']
    grid=np.asarray(method['grid']); rng=torch.Generator(device='cpu').manual_seed(seed)
    if sampler is None:
        def sampler(field,x,method,chunk):
            return sample(field,x,grid,chunk,method['solver'])
    gen_seconds=feat_seconds=0.; feats=[]; started=time.perf_counter(); consumed=0
    # Warm up using a distinct, unused noise panel, so measurements are comparable.
    if cfg['warmup']:
        w=torch.zeros((min(batch,total),3072),device=device)
        _=sampler(field,w,method,chunk);sync(device);del w,_
    progress=max(1,total//10); milestone=progress
    for off in range(0,total,batch):
        n=min(batch,total-off)
        x=torch.randn((n,3072),generator=rng).to(device)
        sync(device); t=time.perf_counter(); y=sampler(field,x,method,chunk); sync(device);gen_seconds+=time.perf_counter()-t
        if not torch.isfinite(y).all().item(): raise FloatingPointError(f'Non-finite output for {method["name"]}')
        t=time.perf_counter()
        img=(y.reshape(-1,3,32,32)*127.5+128.).clamp(0,255).to(torch.uint8)
        out=feature(img).detach().float().cpu().numpy(); sync(device);feat_seconds+=time.perf_counter()-t
        if out.ndim!=2 or len(out)!=n or not np.isfinite(out).all(): raise ValueError('Invalid Inception feature tensor')
        feats.append(out);consumed+=n
        if consumed>=milestone or consumed==total:
            log(f'    {method["name"]}: {consumed}/{total} images'); milestone=consumed+progress
    z=np.concatenate(feats);del feats
    assert consumed==total and len(z)==total
    t=time.perf_counter(); distance=metric(z); stats_sec=time.perf_counter()-t
    return {'fid':float(distance),'fid_n':consumed,'fid_seed':seed,'total_generation_nfe':consumed*method['nfe'],
            'warmup_generation_nfe':min(batch,total)*method['nfe'] if cfg['warmup'] else 0,
            'generation_seconds':gen_seconds,'generation_ms_per_image':gen_seconds/consumed*1000.,
            'feature_seconds':feat_seconds,'fid_statistics_seconds':stats_sec,'total_seconds':time.perf_counter()-started}


def fake_backend(device):
    """Only for smoke mode: simple deterministic 12-D synthetic feature moments, NOT image FID."""
    def feature(img):
        x=img.float()/255.
        return torch.cat([x.mean((2,3)),x.std((2,3)),x[:,:,:16,:].mean((2,3)),x[:,:,:,16:].mean((2,3))],dim=1)
    mu=np.full(12,.5);cov=np.eye(12)*.1
    return feature,Distance(mu,cov),{'metric':'synthetic_smoke_distance_NOT_FID','feature_dim':12}

