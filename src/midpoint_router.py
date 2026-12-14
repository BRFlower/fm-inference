"""Learn a sample-dependent remaining-RK2 route from actual counterfactual FID moments."""
import argparse
import csv
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import eigh

from followup import atomic_json, freeze, load_baseline, log, read_json, rig
from midpoint_adaptive import prefix, vec_velocity, benchmark
from midpoint_drift import sample_policy as drift_sampler
from midpoint_search import smoke_run
from quality import fid_job, sha, Distance
from reporting import write_csv
from study import sync


TRAIN_SEED, SELECT_SEED, CONFIRM_SEED, TIMING_SEED = 202686, 202687, 202688, 202689
ROUTES = [(u,a,b) for u,a,b in product((.76,.82,.88,.92),(.5,.65),(.75,.85))]+[(.88,.5,.8),(.88,.5,.825)]
ROUTES = [list(route) for route in ROUTES]
SIGNALS = ['acceleration_growth','acceleration_turn','relative_velocity_change','endpoint_drift',
           'state_rms','velocity_rms','endpoint_rms','coarse_energy_fraction','endpoint_clipped_fraction','state_velocity_cosine']
SNAPSHOTS = (0,10,20,30,40)
SHIFTS = (1,7,13)


def previous_inputs(baseline,drift):
    cfg,protocol,checkpoint,_,_=load_baseline(baseline)
    baseline_hash=sha(baseline)
    with zipfile.ZipFile(drift) as z:
        prior=json.loads(z.read('config.json'))
        if (prior['version']!='midpoint-drift-v7.2' or prior['sources']['v4_sha256']!=baseline_hash
                or prior['checkpoint']!=checkpoint or prior['fid_protocol']!=protocol):
            raise ValueError('Use matching v4 and completed v7.2 result archives.')
        seeds=set(cfg['fid_seeds']) | {prior['screen_seed'],prior['timing_seed'],*prior['confirm_seeds']}
        if seeds & {TRAIN_SEED,SELECT_SEED,CONFIRM_SEED,TIMING_SEED}:
            raise ValueError('New noise panels overlap the prior experiment.')
        winners=json.loads(z.read('winners.json'))
        rows=list(csv.DictReader(io.StringIO(z.read('confirm_metrics.csv').decode('utf-8'))))
        references=[]
        for nfe in (6,8):
            method=winners[str(nfe)]['adaptive']
            if method['nfe']!=nfe or not any(r['name']==method['name'] and int(r['fid_n'])==50000
                                             and np.isfinite(float(r['fid'])) for r in rows):
                raise ValueError('Missing completed v7.2 adaptive reference.')
            references.append({'name':f'v72_adaptive_{nfe}','nfe':nfe,'kind':'legacy','legacy':method})
        t1=prior['grids']['6'][1]
    if not t1<min(route[0] for route in ROUTES):
        raise ValueError('Route middle time predates the shared prefix.')
    return cfg,protocol,checkpoint,t1,references,{'v4_sha256':baseline_hash,'v72_sha256':sha(drift)}


@torch.inference_mode()
def route_prefix(field,x,t1,chunk,needs_signals=True):
    x,k1,signals=prefix(field,x,[0.,t1,1.],chunk,needs_signals)
    if not needs_signals:
        return x,k1,None
    endpoint=x+(1-t1)*k1
    image=endpoint.reshape(-1,3,32,32)
    def rms(a):
        return a.square().mean(dim=1).sqrt()
    coarse=F.avg_pool2d(image,4,4).flatten(1)
    xx,vv=rms(x),rms(k1)
    extra=torch.stack((xx,vv,rms(endpoint),coarse.square().mean(dim=1)/endpoint.square().mean(dim=1).clamp_min(1e-8),
                       (endpoint.abs()>1).float().mean(dim=1),(x*k1).mean(dim=1)/(xx*vv).clamp_min(1e-8)),dim=1)
    return x,k1,torch.cat((signals,extra),dim=1)


def context_signals(x,k1,t1,base):
    """More spatial information from the three already-computed prefix velocities."""
    image=x.reshape(-1,3,32,32)
    motion=((1-t1)*k1).reshape_as(image)
    endpoint=image+motion
    columns=[base]
    for a in (image,motion,endpoint):
        columns.extend((a.mean((2,3)),a.square().mean((2,3)).sqrt(),
                        a.abs().mean((2,3)),(a.abs()>1).float().mean((2,3)),
                        (a[:,:,1:,:]-a[:,:,:-1,:]).square().mean((2,3)).sqrt(),
                        (a[:,:,:,1:]-a[:,:,:,:-1]).square().mean((2,3)).sqrt(),
                        F.avg_pool2d(a,8).flatten(1),
                        F.avg_pool2d(a.square(),16).flatten(1)))
    columns.append((image*motion).mean((2,3)))
    return torch.cat(columns,dim=1)


@torch.inference_mode()
def finish_route(field,x,k1,t1,parameters,chunk):
    """Three remaining field evaluations, with individual time labels in each batch."""
    if parameters.ndim==1:
        parameters=parameters.expand(len(x),-1)
    u,a,b=(parameters[:,i:i+1] for i in range(3))
    h=u-t1
    k2=vec_velocity(field,x+a*h*k1,(t1+a*h).flatten(),chunk)
    x=x+h*torch.where(a==.5,k2,k1+(k2-k1)/(2*a))
    h=1-u
    k1=vec_velocity(field,x,u.flatten(),chunk)
    k2=vec_velocity(field,x+b*h*k1,(u+b*h).flatten(),chunk)
    return x+h*(k1+(k2-k1)/(2*b))


@torch.inference_mode()
def collect_panel(directory,field,feature,device,cfg,t1,total,seed):
    directory.mkdir(exist_ok=True)
    path=directory/'panel.npz'; meta_path=directory/'meta.json'
    if path.exists() and meta_path.exists():
        with np.load(path,allow_pickle=False) as z:
            features,signals=z['features'],z['signals']
        meta=read_json(meta_path)
        if features.shape[:2]!=(len(ROUTES),total) or signals.shape!=(total,len(SIGNALS)) or meta['seed']!=seed:
            raise ValueError('Cached route panel differs from frozen experiment.')
        log(f'Reused route panel seed {seed}')
        return features,signals,meta
    batch,chunk=cfg['fid_batch'],cfg['chunk']
    rng=torch.Generator(device='cpu').manual_seed(seed)
    routes=torch.tensor(ROUTES,device=device,dtype=torch.float32)
    warmup=min(total,batch) if cfg['warmup'] else 0
    started=time.perf_counter()
    if warmup:
        x,k1,_=route_prefix(field,torch.zeros((warmup,3072),device=device),t1,chunk)
        for route in routes:
            finish_route(field,x,k1,t1,route,chunk)
        sync(device)
    features=None; signals=np.empty((total,len(SIGNALS)),np.float32)
    for offset in range(0,total,batch):
        n=min(batch,total-offset)
        noise=torch.randn((n,3072),generator=rng).to(device)
        x,k1,obs=route_prefix(field,noise,t1,chunk)
        signals[offset:offset+n]=obs.cpu().numpy()
        for index,route in enumerate(routes):
            y=finish_route(field,x,k1,t1,route,chunk)
            if not torch.isfinite(y).all():
                raise FloatingPointError('Nonfinite route output.')
            pixels=(y.reshape(-1,3,32,32)*127.5+128).clamp(0,255).to(torch.uint8)
            out=feature(pixels).detach().float().cpu().numpy()
            if features is None:
                features=np.empty((len(ROUTES),total,out.shape[1]),np.float32)
            features[index,offset:offset+n]=out
        if offset//batch%16==0 or offset+n==total:
            log(f'Route panel {seed}: {offset+n}/{total} images')
    if not np.isfinite(features).all() or not np.isfinite(signals).all():
        raise FloatingPointError('Nonfinite calibration data.')
    temp=directory/'panel.npz.tmp'
    with temp.open('wb') as f:
        np.savez(f,features=features,signals=signals)
    temp.replace(path)
    meta={'seed':seed,'samples':total,'routes':len(ROUTES),'warmup_samples':warmup,
          'network_calls':(total+warmup)*(3+3*len(ROUTES)),'seconds':time.perf_counter()-started}
    atomic_json(meta_path,meta)
    return features,signals,meta


def fid_and_covariance_gradient(metric,mu,cov):
    mu,cov=mu.cpu().numpy(),cov.cpu().numpy()
    scaled=metric.sqrt@cov@metric.sqrt
    eigenvalues,vectors=eigh((scaled+scaled.T)/2,check_finite=False)
    floor=max(float(eigenvalues[-1])*1e-9,1e-15)
    fid=float(np.sum((mu-metric.mu)**2)+np.trace(cov)+metric.trace-2*np.sqrt(np.maximum(eigenvalues,0)).sum())
    invsqrt=(vectors/np.sqrt(np.maximum(eigenvalues,floor)))@vectors.T
    gradient=np.eye(len(mu))-metric.sqrt@invsqrt@metric.sqrt
    return fid,(gradient+gradient.T)/2,int(np.sum(eigenvalues<floor))


@torch.no_grad()
def objective(features,probabilities,metric):
    """Exact relaxed distribution moments, and FID derivative along the route simplex."""
    n=features.shape[1]
    weights=probabilities.T.contiguous()
    mean=(features*weights[...,None]).sum(dim=(0,1))/n
    centered=features-mean
    weighted=(centered*weights.clamp_min(0).sqrt()[...,None]).flatten(0,1)
    cov=weighted.T@weighted/(n-1)
    fid,gradient,clipped=fid_and_covariance_gradient(metric,mean,cov)
    g=torch.as_tensor(gradient,device=features.device,dtype=features.dtype)
    real=torch.as_tensor(metric.mu,device=features.device,dtype=features.dtype)
    derivative=(2*(centered@(mean-real))/n+((centered@g)*centered).sum(dim=-1)/(n-1)).T.contiguous()
    return fid,derivative,clipped


def train_snapshots(features,signals,metric,shortlist,fixed_scores,kind,device):
    # Use only calibration-derived normalization. The generator is never differentiated.
    start=time.perf_counter()
    dims=[3] if kind=='drift_only' else list(range(len(SIGNALS)))
    observed=signals[:,dims].astype(np.float64)
    mu=observed.mean(axis=0); std=np.maximum(observed.std(axis=0),1e-6)
    x=torch.as_tensor(np.clip((observed-mu)/std,-4,4),device=device,dtype=torch.float64)
    f=torch.as_tensor(np.ascontiguousarray(features[shortlist]),device=device,dtype=torch.float64)
    difference=np.asarray([fixed_scores[i] for i in shortlist]); difference-=difference.min()
    bias=torch.nn.Parameter(torch.as_tensor(-.4*difference,device=device,dtype=torch.float64))
    weight=torch.nn.Parameter(torch.zeros((len(dims),len(shortlist)),device=device,dtype=torch.float64))
    parameters=[bias] if kind=='mixture' else [weight,bias]
    optimizer=torch.optim.Adam(parameters,lr=.05)
    snapshots=[]; trace=[]
    for step in range(SNAPSHOTS[-1]+1):
        logits=bias.expand(len(x),-1) if kind=='mixture' else x@weight+bias
        probabilities=logits.softmax(dim=1)
        fid,grad,clipped=objective(f,probabilities.detach(),metric)
        trace.append({'step':step,'relaxed_fid':fid,'clipped_eigenvalues':clipped})
        if step in SNAPSHOTS:
            snapshots.append({'name':f'{kind}_{step}','kind':kind,'nfe':6,'shortlist':shortlist,'dims':dims,
                              'mean':mu.tolist(),'std':std.tolist(),'weight':weight.detach().cpu().tolist(),
                              'bias':bias.detach().cpu().tolist(),'step':step,'assignment':'cdf','shift':0})
        if step<SNAPSHOTS[-1]:
            optimizer.zero_grad()
            probabilities.backward(grad)
            if kind!='mixture':
                # Mild ridge keeps the selector small and discourages thresholds that overfit rare samples.
                (.002*weight.square().sum()).backward()
            optimizer.step()
        if step%10==0:
            log(f'{kind}: relaxed calibration FID {fid:.5f} at step {step}')
    sync(device)
    return {'snapshots':snapshots,'trace':trace,'seconds':time.perf_counter()-start}


def route_indices(method,signals):
    if method['kind']=='fixed':
        return torch.full((len(signals),),method['route'],device=signals.device,dtype=torch.long)
    device=signals.device
    bias=torch.as_tensor(method['bias'],device=device,dtype=torch.float64)
    if method['kind']=='mixture':
        logits=bias.expand(len(signals),-1)
    else:
        observed=signals[:,method['dims']].double()
        mu=torch.as_tensor(method['mean'],device=device,dtype=torch.float64)
        std=torch.as_tensor(method['std'],device=device,dtype=torch.float64)
        weight=torch.as_tensor(method['weight'],device=device,dtype=torch.float64)
        design=((observed-mu)/std).clamp(-4,4)
        if method.get('quadratic_pairs'):
            pairs=torch.as_tensor(method['quadratic_pairs'],device=device,dtype=torch.long)
            design=torch.cat((design,design[:,pairs[:,0]]*design[:,pairs[:,1]]),dim=1)
        logits=design@weight+bias
    if method['assignment']=='argmax':
        index=logits.argmax(dim=1)
    else:
        # Stratified uniforms are independent of individual noise under the IID panel protocol.
        u=(torch.arange(len(signals),device=device,dtype=torch.float64)+.5)/len(signals)
        index=(u[:,None]>logits.softmax(dim=1).cumsum(dim=1)).sum(dim=1).clamp_max(logits.shape[1]-1)
    routes=torch.as_tensor(method['shortlist'],device=device,dtype=torch.long)[index]
    return routes.roll(method['shift']) if method['shift'] else routes


def panel_assign(method,signals,batch):
    return np.concatenate([route_indices(method,torch.from_numpy(signals[i:i+batch])).numpy() for i in range(0,len(signals),batch)])


def panel_fid(metric,features,signals,method,batch):
    chosen=panel_assign(method,signals,batch)
    return float(metric(features[chosen,np.arange(len(chosen))]))


def optimize(directory,metric,train_x,train_s,select_x,select_s,batch,t1,device):
    result_path=directory/'selection.json'
    if result_path.exists():
        return read_json(result_path)
    train_fixed=[float(metric(f)) for f in train_x]
    select_fixed=[float(metric(f)) for f in select_x]
    # Keep the five best and the best route in each middle-time group, including the historical fixed route.
    shortlist=set(np.argsort(train_fixed)[:5].tolist())
    for u in sorted({r[0] for r in ROUTES}):
        shortlist.add(min((i for i,r in enumerate(ROUTES) if r[0]==u),key=train_fixed.__getitem__))
    shortlist.add(ROUTES.index([.88,.5,.825]))
    shortlist=sorted(shortlist)
    result={'train_fixed':train_fixed,'select_fixed':select_fixed,'shortlist':shortlist,'training':{},'candidates':[]}
    winners={}
    best_fixed=int(np.argmin(select_fixed))
    winners['fixed']={'name':'fixed_6','kind':'fixed','nfe':6,'route':best_fixed,'t1':t1}
    for kind in ('mixture','drift_only','router'):
        path=directory/f'train_{kind}.json'
        if path.exists():
            training=read_json(path)
        else:
            training=train_snapshots(train_x,train_s,metric,shortlist,train_fixed,kind,device)
            atomic_json(path,training)
        result['training'][kind]={'seconds':training['seconds'],'trace':training['trace']}
        scored=[]
        for method in training['snapshots']:
            for assignment in (('cdf',) if kind=='mixture' else ('cdf','argmax')):
                candidate=dict(method,assignment=assignment,t1=t1)
                train_fid=panel_fid(metric,train_x,train_s,candidate,batch)
                select_fid=panel_fid(metric,select_x,select_s,candidate,batch)
                scored.append({'method':candidate,'train_fid':train_fid,'select_fid':select_fid})
        winner=min(scored,key=lambda row:row['select_fid'])
        winners[kind]=dict(winner['method'],name=f'{kind}_6')
        result['candidates'].extend(scored)
        log(f'{kind}: best independent selection FID {winner["select_fid"]:.5f}; step {winner["method"]["step"]}, {winner["method"]["assignment"]}')
    # Diagnostic only: give each selection image access to future route features.
    # This cannot be executed at inference with 6 NFE and is not used to pick any policy.
    diagnostic_routes=sorted(set(shortlist)|{best_fixed})
    f=torch.as_tensor(np.ascontiguousarray(select_x[diagnostic_routes]),device=device,dtype=torch.float64)
    probabilities=torch.zeros((len(select_s),len(diagnostic_routes)),device=device,dtype=torch.float64)
    probabilities[:,diagnostic_routes.index(best_fixed)]=1
    _,derivative,_=objective(f,probabilities,metric)
    oracle_ids=np.asarray(diagnostic_routes)[derivative.argmin(dim=1).cpu().numpy()]
    result['future_feature_diagnostic']={'fid':float(metric(select_x[oracle_ids,np.arange(len(oracle_ids))])),
                                         'deployable':False,'reference_fixed_fid':select_fixed[best_fixed]}
    result['winners']=winners
    atomic_json(result_path,result)
    return result


@torch.inference_mode()
def routed_sample(field,x,method,chunk,return_indices=False):
    if method['kind']=='legacy':
        return drift_sampler(field,x,method['legacy'],chunk),None
    need_signals=method['kind'] not in ('fixed','mixture')
    x,k1,signals=route_prefix(field,x,method['t1'],chunk,need_signals)
    if need_signals and method.get('feature_mode')=='context':
        signals=context_signals(x,k1,method['t1'],signals)
    chosen=route_indices(method,signals if need_signals else x[:,:1])
    parameters=torch.as_tensor(ROUTES,device=x.device,dtype=x.dtype)[chosen]
    return finish_route(field,x,k1,method['t1'],parameters,chunk),chosen


def sample_policy(field,x,method,chunk):
    return routed_sample(field,x,method,chunk)[0]


def method_id(method):
    return hashlib.sha256(json.dumps({k:v for k,v in method.items() if k!='name'},sort_keys=True).encode()).hexdigest()[:24]


def evaluate(directory,field,feature,metric,method,device,cfg):
    sid=method_id(method); path=directory/f'{sid}.json'
    if path.exists():
        row=read_json(path)
    else:
        route_list=[]
        def sampler(field,x,method,chunk):
            y,ids=routed_sample(field,x,method,chunk)
            if ids is not None:
                route_list.append(ids)
            return y
        row=fid_job(field,feature,metric,method,device,cfg,CONFIRM_SEED,log,sampler=sampler)
        if route_list:
            ids=torch.cat(route_list)[-cfg['fid_n']:].cpu().numpy()
            values,counts=np.unique(ids,return_counts=True)
            row['route_distribution']={str(int(i)):int(n) for i,n in zip(values,counts)}
        else:
            row['route_distribution']={}
        atomic_json(path,row)
    return {'name':method['name'],'kind':method['kind'],'nfe':method['nfe'],'method_id':sid,**row}


def self_check(device,t1):
    rng=np.random.default_rng(177)
    f=torch.as_tensor(rng.normal(size=(3,40,5)),dtype=torch.float64)
    probs=torch.full((40,3),1/3,dtype=torch.float64)
    a=rng.normal(size=(5,5)); metric=Distance(rng.normal(size=5),a@a.T+np.eye(5))
    fid,grad,_=objective(f,probs,metric)
    delta=torch.as_tensor(rng.normal(size=probs.shape),dtype=torch.float64); delta-=delta.mean(dim=1,keepdim=True)
    eps=1e-5
    plus=objective(f,probs+eps*delta,metric)[0]; minus=objective(f,probs-eps*delta,metric)[0]
    np.testing.assert_allclose((plus-minus)/(2*eps),float((grad*delta).sum()),rtol=1e-6,atol=1e-7)
    ids=torch.arange(40)%3; one_hot=F.one_hot(ids,3).double()
    hard=objective(f,one_hot,metric)[0]
    np.testing.assert_allclose(hard,metric(f[ids,torch.arange(40)].numpy()),atol=1e-10)
    x=torch.randn((5,3072),generator=torch.Generator().manual_seed(73)).to(device)
    count=[0]
    def field(x,t):
        count[0]+=len(x)
        return .3*torch.sin(x+(t[:,None] if torch.is_tensor(t) else t))+.1*x
    state,k1,signals=route_prefix(field,x,t1,2)
    indices=torch.tensor([0,4,8,12,17],device=device)
    routes=torch.tensor(ROUTES,device=device,dtype=x.dtype)
    actual=finish_route(field,state,k1,t1,routes[indices],2)
    expected=torch.cat([finish_route(field,state[i:i+1],k1[i:i+1],t1,routes[int(index)],1)
                        for i,index in enumerate(indices)])
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-6)
    count[0]=0
    sample_policy(field,x,{'kind':'fixed','route':5,'t1':t1},2)
    assert count[0]==6*len(x) and signals.shape==(5,len(SIGNALS))
    return {'gradient_check':True,'hard_moments_agree':True,'mixed_time_routes_agree':True,'nfe_check':True}


def pack(output):
    path=output/'fm-midpoint-router-results.zip'; temp=output/'.fm-midpoint-router-results.zip.tmp'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(output.rglob('*')):
            if file.is_file() and file.suffix in ('.json','.csv'):
                z.write(file,file.relative_to(output))
    temp.replace(path)
    log(f'RESULTS_READY {path.resolve()}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('run','screen','confirm','smoke'))
    p.add_argument('--baseline',type=Path,default=Path('fm-v4-pilot/fm-v4-results.zip'))
    p.add_argument('--drift',type=Path,default=Path('fm-midpoint-drift/fm-midpoint-drift-results.zip'))
    p.add_argument('--out',type=Path); p.add_argument('--device')
    p.add_argument('--checkpoint-dir',type=Path,default=Path('fm-checkpoints'))
    p.add_argument('--fid-cache',type=Path,default=Path('fm-checkpoints/fid'))
    p.add_argument('--cifar-root',type=Path,default=Path('fm-checkpoints/cifar10'))
    p.add_argument('--no-download',action='store_true')
    args=p.parse_args(); smoke=args.stage=='smoke'
    if smoke:
        cfg,protocol,checkpoint,_,sources=smoke_run(); t1=.366
        references=[{'name':f'v72_adaptive_{nfe}','nfe':nfe,'kind':'legacy','legacy':{'name':f'old{nfe}','grid':grid,'stages':[.75,.85],'cuts':[.03],'shift':0}}
                    for nfe,grid in [(6,[0.,t1,.88,1.]),(8,[0.,.2745,.623,.94912,1.])]]
    else:
        cfg,protocol,checkpoint,t1,references,sources=previous_inputs(args.baseline,args.drift)
    device=torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable.')
    torch.set_num_threads(cfg['cpu_threads']); torch.set_float32_matmul_precision('highest')
    if device.type=='cuda': torch.backends.cudnn.allow_tf32=False
    checks=self_check(device,t1)
    n,confirm_n,blocks=(48,40,2) if smoke else (4096,10000,20)
    output=args.out or Path('fm-midpoint-router-smoke' if smoke else 'fm-midpoint-router')
    output.mkdir(parents=True,exist_ok=True)
    selection_path=output/'selection.json'
    if args.stage=='confirm' and not selection_path.exists(): p.error('Run screen first using the same --out.')
    freeze(output/'config.json',{'version':'midpoint-router-v8.0','sources':sources,'checkpoint':checkpoint,'fid_protocol':protocol,
           't1':t1,'routes':ROUTES,'signals':SIGNALS,'train_seed':TRAIN_SEED,'select_seed':SELECT_SEED,'confirm_seed':CONFIRM_SEED,
           'timing_seed':TIMING_SEED,'train_n':n,'select_n':n,'confirm_n':confirm_n,'snapshots':list(SNAPSHOTS),'references':references,
           'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                      'device':str(device),'dtype':cfg['dtype'],'fid_batch':cfg['fid_batch'],'chunk':cfg['chunk'],'warmup':cfg['warmup']}})
    atomic_json(output/'self_check.json',checks)
    field,feature,metric=rig(cfg,protocol,checkpoint,args,device)
    if smoke:
        base=field; field=lambda x,t:base(x,t[:,None] if torch.is_tensor(t) else t)
    if args.stage!='confirm':
        tx,ts,tc=collect_panel(output/'train_panel',field,feature,device,cfg,t1,n,TRAIN_SEED)
        sx,ss,sc=collect_panel(output/'select_panel',field,feature,device,cfg,t1,n,SELECT_SEED)
        atomic_json(output/'panel_costs.json',[tc,sc])
        selection=optimize(output,metric,tx,ts,sx,ss,cfg['fid_batch'],t1,device)
        rows=[{'route':i,'middle_time':r[0],'stage2':r[1],'stage3':r[2],
               'train_fid':selection['train_fixed'][i],'select_fid':selection['select_fixed'][i]} for i,r in enumerate(ROUTES)]
        write_csv(output/'fixed_routes.csv',rows)
        write_csv(output/'selector_candidates.csv',[{'kind':row['method']['kind'],'step':row['method']['step'],
                 'assignment':row['method']['assignment'],'train_fid':row['train_fid'],'select_fid':row['select_fid']} for row in selection['candidates']])
        del tx,ts,sx,ss
    if args.stage!='screen':
        winners=read_json(selection_path)['winners']; methods=list(winners.values())+references
        methods.extend(dict(winners['router'],name=f'router_shuffle{shift}_6',shift=shift) for shift in SHIFTS)
        directory=output/'confirm_cache'; directory.mkdir(exist_ok=True)
        # The common FID runner only uses grid for its default sampler; all routes here specify a custom sampler.
        methods=[dict(m,grid=m.get('grid',m['legacy']['grid'] if m['kind']=='legacy' else [0.,t1,.88,1.]),solver=m['kind']) for m in methods]
        rows=[evaluate(directory,field,feature,metric,m,device,dict(cfg,fid_n=confirm_n)) for m in methods]
        by={r['name']:r for r in rows}
        for shift in SHIFTS: assert by['router_6']['route_distribution']==by[f'router_shuffle{shift}_6']['route_distribution']
        write_csv(output/'confirm_metrics.csv',[dict(row,route_distribution=json.dumps(row['route_distribution'],sort_keys=True)) for row in rows])
        refs=['fixed_6','mixture_6','drift_only_6','v72_adaptive_6','v72_adaptive_8']+[f'router_shuffle{s}_6' for s in SHIFTS]
        write_csv(output/'comparison.csv',[{'method':'router_6','reference':ref,'fid_delta':by['router_6']['fid']-by[ref]['fid']} for ref in refs])
        for row in rows: log(f'{row["name"]}: independent FID {row["fid"]:.5f}')
        raw,summaries=[],[]
        for label,left,right in [('router_vs_fixed6',winners['router'],winners['fixed']),('router_vs_previous8',winners['router'],references[1])]:
            details,summary=benchmark(label,left,right,field,device,cfg,blocks,sampler=sample_policy,seed=TIMING_SEED)
            raw.extend(details); summaries.append(summary)
        write_csv(output/'timing_raw.csv',raw); write_csv(output/'timing_summary.csv',summaries)
    pack(output)


if __name__=='__main__':
    main()
