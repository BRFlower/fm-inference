"""Fixed-NFE RK2 stage selection using sample-dependent velocity signals."""
import argparse
import csv
import hashlib
import io
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median
import time
import zipfile

import numpy as np
import torch

from followup import atomic_json, freeze, load_baseline, log, read_json, rig, schedule_id
from midpoint_search import smoke_run
from numerics import velocity
from quality import fid_job, sha
from reporting import write_csv
from study import sync


SCREEN_SEED, CONFIRM_SEED, TIMING_SEED = 202674, 202675, 202676
STAGES = (.35, .45, .5, .6, .65, .7, .75, .8, .85, .9, .95)
SIGNALS = ('acceleration_growth', 'acceleration_turn', 'relative_velocity_change', 'endpoint_drift')
QUANTILES = (.25, .5, .75)


def spec(name, grid, mode, **params):
    grid = np.asarray(grid, dtype=np.float64)
    if grid[0] != 0 or grid[-1] != 1 or len(grid) not in (4,5) or not np.all(np.diff(grid) > 0):
        raise ValueError('Expected a strictly increasing 6/8 NFE grid.')
    return {'name':name, 'solver':'adaptive_rk2', 'nfe':2*(len(grid)-1), 'grid':grid.tolist(), 'mode':mode, **params}


def method_id(method):
    return hashlib.sha256(json.dumps({k:v for k,v in method.items() if k!='name'},sort_keys=True).encode()).hexdigest()[:24]


def previous_inputs(baseline, factorial, secant):
    cfg, protocol, checkpoint, _, _ = load_baseline(baseline)
    baseline_hash = sha(baseline)
    factorial_hash = sha(factorial)
    with zipfile.ZipFile(factorial) as archive:
        prior = json.loads(archive.read('config.json'))
        if (prior['version']!='midpoint-factorial-v5.5' or prior['sources']['v4_sha256']!=baseline_hash
                or prior['checkpoint']!=checkpoint or prior['fid_protocol']!=protocol):
            raise ValueError('Mismatched v4/v5.5 source results.')
        winners = json.loads(archive.read('winners.json'))
        grids = {nfe:winners[f'direct_{nfe}']['grid'] for nfe in (6,8)}
        prior_seeds = {prior[k] for k in ('probe_seed','screen_seed','confirm_seed')}
    with zipfile.ZipFile(secant) as archive:
        prior = json.loads(archive.read('config.json'))
        if (prior['version']!='midpoint-secant-v7.0' or prior['sources']['v4_sha256']!=baseline_hash
                or prior['sources']['v55_sha256']!=factorial_hash or prior['checkpoint']!=checkpoint
                or prior['fid_protocol']!=protocol):
            raise ValueError('Mismatched v7.0 source results.')
        rk = json.loads(archive.read('winners.json'))['rk2']
        rows = list(csv.DictReader(io.StringIO(archive.read('confirm_metrics.csv').decode('utf-8'))))
        valid = any(r['name']=='rk2_selected_6' and int(r['fid_n'])==10000 and int(r['fid_seed'])==prior['confirm_seed']
                    and np.isfinite(float(r['fid'])) for r in rows)
        if not valid or rk['grid']!=grids[6] or rk['params']['stages'][:2]!=[.5,.5] or rk['params']['stages'][-1]!=.75:
            raise ValueError('Expected the confirmed v7.0 late-stage RK2 winner.')
        if prior['historical']['8']['grid']!=grids[8]:
            raise ValueError('Historical 8-NFE grid differs.')
        prior_seeds |= {prior[k] for k in ('screen_seed','confirm_seed','timing_seed')}
    if (prior_seeds | set(cfg['fid_seeds'])) & {SCREEN_SEED, CONFIRM_SEED, TIMING_SEED}:
        raise ValueError('New seeds overlap earlier runs.')
    return cfg,protocol,checkpoint,grids,{'v4_sha256':baseline_hash,'v55_sha256':factorial_hash,'v70_sha256':sha(secant)}


def vec_velocity(field, x, t, chunk):
    if not torch.is_tensor(t):
        return velocity(field,x,t,chunk)
    if len(x)<=chunk:
        return field(x,t)
    return torch.cat([field(a,b) for a,b in zip(x.split(chunk),t.split(chunk))],dim=0)


def norms(x):
    return torch.linalg.vector_norm(x,dim=1)


@torch.inference_mode()
def prefix(field, x, grid, chunk, compute_signals=True):
    """Integrate all earlier steps, then compute the final step's first velocity."""
    for t,end in zip(grid[:-2],grid[1:-1]):
        h=end-t
        first=velocity(field,x,t,chunk)
        midpoint=x+.5*h*first
        second=velocity(field,midpoint,t+.5*h,chunk)
        x=x+h*second
    t=grid[-2]
    k1=velocity(field,x,t,chunk)
    if not compute_signals:
        return x,k1,None
    # The previous completed midpoint step supplies two velocity estimates.
    a_left=second-first
    a_right=k1-second
    n0,n1=norms(a_left),norms(a_right)
    acceleration_growth=(n1-n0)/(n1+n0).clamp_min(1e-8)
    acceleration_turn=1-((a_left*a_right).sum(dim=1)/(n0*n1).clamp_min(1e-8)).clamp(-1,1)
    relative_velocity_change=n1/(norms(k1)+norms(second)).clamp_min(1e-8)
    prior_endpoint=midpoint+(1-(grid[-3]+.5*h))*second
    current_endpoint=x+(1-t)*k1
    endpoint_drift=norms(current_endpoint-prior_endpoint)/(norms(current_endpoint)+norms(prior_endpoint)).clamp_min(1e-8)
    signals=torch.stack((acceleration_growth,acceleration_turn,relative_velocity_change,endpoint_drift),dim=1)
    return x,k1,signals


def complete(field, x, k1, grid, stage, chunk):
    t=grid[-2]
    h=grid[-1]-t
    if not torch.is_tensor(stage):
        stage=torch.full((len(x),),stage,device=x.device,dtype=x.dtype)
    a=stage[:,None]
    k2=vec_velocity(field,x+h*a*k1,t+h*stage,chunk)
    return x+h*torch.where(a==.5,k2,k1+(k2-k1)/(2*a))


def select_stages(method, signals):
    mode=method['mode']
    if mode=='fixed':
        return torch.full((len(signals),),method['stage'],device=signals.device,dtype=signals.dtype)
    if mode=='random_mix':
        count=round(len(signals)*method['fraction'])
        mask=torch.arange(len(signals),device=signals.device)<count
    else:
        mask=signals[:,SIGNALS.index(method['signal'])]>method['threshold']
        if mode=='shuffled':
            # Same marginal stage distribution on each batch, independent of its own sample.
            mask=mask.roll(1)
    return torch.where(mask,torch.full_like(signals[:,0],method['high']),torch.full_like(signals[:,0],method['low']))


@torch.inference_mode()
def policy_step(field,x,method,chunk):
    state,k1,signals=prefix(field,x,method['grid'],chunk,method['mode'] in ('adaptive','shuffled'))
    stages=select_stages(method,signals if signals is not None else k1[:,:1])
    return complete(field,state,k1,method['grid'],stages,chunk),stages


def sample_policy(field,x,method,chunk):
    return policy_step(field,x,method,chunk)[0]


def stage_mask(method, signal_panel, batch):
    # Use the same float32 comparisons as inference and the same batch boundaries.
    parts=[]
    for start in range(0,len(signal_panel),batch):
        stage=select_stages(method,torch.from_numpy(signal_panel[start:start+batch])).numpy()
        parts.append(stage)
    return np.concatenate(parts)


@torch.inference_mode()
def collect_panel(directory,field,feature,device,cfg,grid,stages=STAGES,seed=SCREEN_SEED):
    directory.mkdir(exist_ok=True)
    path=directory/'features.npz'
    meta_path=directory/'panel_meta.json'
    if path.exists() and meta_path.exists():
        with np.load(path,allow_pickle=False) as z:
            features,signals=z['features'],z['signals']
        meta=read_json(meta_path)
        if features.shape[:2]!=(len(stages),cfg['fid_n']) or signals.shape!=(cfg['fid_n'],len(SIGNALS)):
            raise ValueError('Panel cache shape differs from this run.')
        log(f'Reused {2*(len(grid)-1)} NFE shared final-stage panel')
        return features,signals,meta
    batch,chunk,total=cfg['fid_batch'],cfg['chunk'],cfg['fid_n']
    rng=torch.Generator(device='cpu').manual_seed(seed)
    start_clock=time.perf_counter()
    warmups=min(batch,total) if cfg['warmup'] else 0
    if warmups:
        z=torch.zeros((warmups,3072),device=device)
        state,k1,_=prefix(field,z,grid,chunk)
        for stage in stages:
            complete(field,state,k1,grid,stage,chunk)
        sync(device)
    parts=[[] for _ in stages]
    signal_parts=[]
    generation_time,feature_time=0.,0.
    for offset in range(0,total,batch):
        n=min(batch,total-offset)
        noise=torch.randn((n,3072),generator=rng).to(device)
        sync(device)
        start=time.perf_counter()
        state,k1,signals=prefix(field,noise,grid,chunk)
        sync(device)
        generation_time+=time.perf_counter()-start
        signal_parts.append(signals.cpu().numpy())
        for index,stage in enumerate(stages):
            sync(device)
            start=time.perf_counter()
            output=complete(field,state,k1,grid,stage,chunk)
            sync(device)
            generation_time+=time.perf_counter()-start
            if not torch.isfinite(output).all():
                raise FloatingPointError('Non-finite output in stage panel.')
            start=time.perf_counter()
            images=(output.reshape(-1,3,32,32)*127.5+128).clamp(0,255).to(torch.uint8)
            out=feature(images).detach().float().cpu().numpy()
            sync(device)
            feature_time+=time.perf_counter()-start
            parts[index].append(out)
        if offset//batch%16==0 or offset+n==total:
            log(f'Shared stage panel: {offset+n}/{total} images across {len(stages)} stages')
    features=np.stack([np.concatenate(part) for part in parts])
    signals=np.concatenate(signal_parts)
    if not np.isfinite(features).all() or not np.isfinite(signals).all():
        raise FloatingPointError('Non-finite feature panel.')
    tmp=directory/'features.npz.tmp'
    with tmp.open('wb') as out:
        np.savez(out,features=features,signals=signals)
    tmp.replace(path)
    nfe=2*(len(grid)-1)
    meta={'nfe':nfe,'screen_n':total,'candidates':len(stages),'prefix_calls_per_sample':nfe-1,
          'final_calls_per_sample':len(stages),'warmup_samples':warmups,
          'total_network_calls':(total+warmups)*(nfe-1+len(stages)),
          'generation_seconds':generation_time,'feature_seconds':feature_time,'panel_seconds':time.perf_counter()-start_clock}
    atomic_json(meta_path,meta)
    return features,signals,meta


def score_policy(metric, features, signals, method, batch):
    chosen=stage_mask(method,signals,batch)
    if method['mode']=='fixed':
        panel=features[STAGES.index(method['stage'])]
    else:
        low=features[STAGES.index(method['low'])]
        high=features[STAGES.index(method['high'])]
        high_mask=chosen==np.float32(method['high'])
        panel=np.where(high_mask[:,None],high,low)
    start=time.perf_counter()
    fid=float(metric(panel))
    return {'name':method['name'],'mode':method['mode'],'method_id':method_id(method),'nfe':method['nfe'],
            'fid':fid,'fid_n':len(panel),'mean_stage':float(chosen.mean(dtype=np.float64)),
            'fraction_high':float(np.mean(chosen==np.float32(method['high']))) if method['mode']!='fixed' else None,
            'fid_seconds':time.perf_counter()-start,'method':method}


def search_policies(directory, metric, features, signals, grid, batch):
    path=directory/'policies.json'
    if path.exists():
        return read_json(path)
    nfe=2*(len(grid)-1)
    fixed=[score_policy(metric,features,signals,spec(f'fixed_{nfe}_{c:g}',grid,'fixed',stage=c),batch) for c in STAGES]
    top=sorted(fixed,key=lambda row:row['fid'])[:3]
    pairs=list(combinations(sorted(row['method']['stage'] for row in top),2))
    # Allow farther-apart stages if a subgroup needs a different formula from the population optimum.
    best_stage=top[0]['method']['stage']
    for stage in (.35,.5,.95):
        pair=tuple(sorted((best_stage,stage)))
        if stage!=best_stage and pair not in pairs:
            pairs.append(pair)
    adaptive,random=[],[]
    for (a,b), signal, q, reverse in product(pairs,SIGNALS,QUANTILES,(False,True)):
        index=SIGNALS.index(signal)
        threshold=float(np.float32(np.quantile(signals[:,index],q)))
        low,high=(b,a) if reverse else (a,b)
        label=f'adaptive_{nfe}_{signal}_{q:g}_{low:g}_{high:g}'
        method=spec(label,grid,'adaptive',signal=signal,threshold=threshold,low=low,high=high,quantile=q)
        adaptive.append(score_policy(metric,features,signals,method,batch))
    for (a,b),fraction in product(pairs,QUANTILES):
        method=spec(f'random_{nfe}_{a:g}_{b:g}_{fraction:g}',grid,'random_mix',low=a,high=b,fraction=fraction)
        random.append(score_policy(metric,features,signals,method,batch))
    winners={key:min(rows,key=lambda row:row['fid']) for key,rows in [('fixed',fixed),('adaptive',adaptive),('random_mix',random)]}
    winner=winners['adaptive']['method']
    shuffled=dict(winner,name=f'shuffled_{nfe}',mode='shuffled')
    shuffle_row=score_policy(metric,features,signals,shuffled,batch)
    result={'pairs':pairs,'fixed':fixed,'adaptive':adaptive,'random_mix':random,'matched_shuffle':shuffle_row,'winners':winners}
    atomic_json(path,result)
    return result


def evaluate(directory,field,feature,metric,method,device,cfg,seed):
    sid=method_id(method)
    path=directory/f'{sid}.json'
    if path.exists():
        row=read_json(path)
        log(f'Reused {method["name"]}')
    else:
        log(f'Evaluating {method["name"]} ({method["nfe"]} NFE)')
        stage_values=[]
        def sampler(field,x,method,chunk):
            output,stages=policy_step(field,x,method,chunk)
            stage_values.append(stages)
            return output
        row=fid_job(field,feature,metric,method,device,cfg,seed,log,sampler=sampler)
        actual=torch.cat(stage_values)[-cfg['fid_n']:].cpu().numpy()
        values,counts=np.unique(actual,return_counts=True)
        row['mean_stage']=float(actual.mean(dtype=np.float64))
        row['stage_distribution']={f'{float(v):.7g}':int(c) for v,c in zip(values,counts)}
        atomic_json(path,row)
    return {'name':method['name'],'nfe':method['nfe'],'mode':method['mode'],'method_id':sid,**row}


@torch.inference_mode()
def benchmark(label,left,right,field,device,cfg,blocks,sampler=sample_policy,seed=TIMING_SEED):
    methods=(left,right)
    rng=torch.Generator(device='cpu').manual_seed(seed)
    batch,chunk=cfg['fid_batch'],cfg['chunk']
    def initial():
        return torch.randn((batch,3072),generator=rng).to(device)
    noise=initial()
    for _ in range(3):
        for method in methods:
            sampler(field,noise,method,chunk)
    sync(device)
    raw,drop=[],[]
    for block in range(blocks):
        noise=initial()
        times=[[],[]]
        for position,index in enumerate((0,1,1,0) if block%2==0 else (1,0,0,1)):
            sync(device)
            start=time.perf_counter()
            sampler(field,noise,methods[index],chunk)
            sync(device)
            ms=(time.perf_counter()-start)*1000/batch
            times[index].append(ms)
            raw.append({'pair':label,'block':block+1,'position':position+1,'method':methods[index]['name'],'ms_per_image':ms})
        drop.append(100*(1-np.mean(times[0])/np.mean(times[1])))
    return raw,{'pair':label,'left':left['name'],'right':right['name'],'blocks':blocks,
                'left_median_ms':median(row['ms_per_image'] for row in raw if row['method']==left['name']),
                'right_median_ms':median(row['ms_per_image'] for row in raw if row['method']==right['name']),
                'median_paired_reduction_pct':median(drop),'p25':float(np.quantile(drop,.25)),'p75':float(np.quantile(drop,.75))}


def self_check(device,grids):
    rng=torch.Generator(device='cpu').manual_seed(175)
    x=torch.randn((5,3072),generator=rng).to(device)
    calls=[0]
    def field(x,t):
        calls[0]+=len(x)
        return .25*torch.sin(x+t[:,None] if torch.is_tensor(t) else x+t)+.13*x
    for nfe,grid in grids.items():
        state,k1,signals=prefix(field,x,grid,2)
        method=spec('check',grid,'adaptive',signal=SIGNALS[0],threshold=float(signals[:,0].median()),low=.5,high=.8)
        stage=select_stages(method,signals)
        actual=complete(field,state,k1,grid,stage,2)
        individual=torch.cat([complete(field,state[i:i+1],k1[i:i+1],grid,float(stage[i]),1) for i in range(len(x))])
        torch.testing.assert_close(actual,individual,atol=2e-6,rtol=1e-6)
        calls[0]=0
        repeat=sample_policy(field,x,method,2)
        assert calls[0]==nfe*len(x)
        torch.testing.assert_close(repeat,actual)
        shuffled=select_stages(dict(method,mode='shuffled'),signals)
        torch.testing.assert_close(stage.sort().values,shuffled.sort().values)
        panel=np.stack([complete(field,state,k1,grid,c,2).cpu().numpy() for c in STAGES])
        mask=stage_mask(method,signals.cpu().numpy(),len(x))==np.float32(method['high'])
        mixed=np.where(mask[:,None],panel[STAGES.index(method['high'])],panel[STAGES.index(method['low'])])
        np.testing.assert_allclose(mixed,actual.cpu().numpy(),atol=2e-6,rtol=1e-6)


def pack(output):
    target=output/'fm-midpoint-adaptive-results.zip'
    temp=output/'.fm-midpoint-adaptive-results.zip.tmp'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix in ('.json','.csv'):
                archive.write(path,path.relative_to(output))
    temp.replace(target)
    log(f'RESULTS_READY {target.resolve()}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('run','screen','confirm','smoke'))
    p.add_argument('--baseline',type=Path,default=Path('fm-v4-pilot/fm-v4-results.zip'))
    p.add_argument('--factorial',type=Path,default=Path('fm-midpoint-factorial/fm-midpoint-factorial-results.zip'))
    p.add_argument('--secant',type=Path,default=Path('fm-midpoint-secant/fm-midpoint-secant-results.zip'))
    p.add_argument('--out',type=Path)
    p.add_argument('--device')
    p.add_argument('--checkpoint-dir',type=Path,default=Path('fm-checkpoints'))
    p.add_argument('--fid-cache',type=Path,default=Path('fm-checkpoints/fid'))
    p.add_argument('--cifar-root',type=Path,default=Path('fm-checkpoints/cifar10'))
    p.add_argument('--no-download',action='store_true')
    args=p.parse_args()
    smoke=args.stage=='smoke'
    if smoke:
        cfg,protocol,checkpoint,_,sources=smoke_run()
        grids={6:[0.,.366,.88,1.],8:[0.,.2745,.623,.94912,1.]}
    else:
        cfg,protocol,checkpoint,grids,sources=previous_inputs(args.baseline,args.factorial,args.secant)
    device=torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable in this environment.')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type=='cuda':
        torch.backends.cudnn.allow_tf32=False
    self_check(device,grids)
    screen_n,confirm_n,blocks=(96,40,2) if smoke else (4096,10000,20)
    output=args.out or Path('fm-midpoint-adaptive-smoke' if smoke else 'fm-midpoint-adaptive')
    output.mkdir(parents=True,exist_ok=True)
    winners_path=output/'winners.json'
    if args.stage=='confirm' and not winners_path.exists():
        p.error('Run screen first using the same --out.')
    freeze(output/'config.json',{'version':'midpoint-adaptive-v7.1','sources':sources,'checkpoint':checkpoint,'fid_protocol':protocol,
           'grids':{str(k):v for k,v in grids.items()},'stages':list(STAGES),'signals':list(SIGNALS),'quantiles':list(QUANTILES),
           'pair_policy':'top3_pairs_plus_best_vs_035_05_095',
           'screen_seed':SCREEN_SEED,'confirm_seed':CONFIRM_SEED,'timing_seed':TIMING_SEED,'screen_n':screen_n,
           'confirm_n':confirm_n,'timing_blocks':blocks,'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,
           'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
           'dtype':cfg['dtype'],'fid_batch':cfg['fid_batch'],'chunk':cfg['chunk'],'warmup':cfg['warmup']}})
    base_field,feature,metric=rig(cfg,protocol,checkpoint,args,device)
    field=(lambda x,t:base_field(x,t[:,None] if torch.is_tensor(t) else t)) if smoke else base_field
    if args.stage!='confirm':
        costs,all_rows,winners=[],[],{}
        for nfe,grid in grids.items():
            directory=output/f'panel_{nfe}'
            features,signals,meta=collect_panel(directory,field,feature,device,dict(cfg,fid_n=screen_n),grid)
            search=search_policies(directory,metric,features,signals,grid,cfg['fid_batch'])
            costs.append(meta)
            for branch in ('fixed','adaptive','random_mix'):
                rows=search[branch]
                all_rows.extend({k:v for k,v in row.items() if k!='method'} for row in rows)
                winner=search['winners'][branch]
                winners[f'{branch}_{nfe}']=dict(winner['method'],name=f'{branch}_{nfe}')
                log(f'{nfe} NFE {branch}: FID={winner["fid"]:.5f}, {winner["method"]}')
            w=search['winners']['adaptive']
            winners[f'shuffled_{nfe}']=dict(w['method'],name=f'shuffled_{nfe}',mode='shuffled')
            winners[f'mean_stage_{nfe}']=spec(f'mean_stage_{nfe}',grid,'fixed',stage=w['mean_stage'])
            all_rows.append({k:v for k,v in search['matched_shuffle'].items() if k!='method'})
            del features,signals
        write_csv(output/'screen_metrics.csv',all_rows)
        write_csv(output/'panel_costs.csv',costs)
        atomic_json(winners_path,winners)
    if args.stage!='screen':
        winners=read_json(winners_path)
        directory=output/'confirm_cache'
        directory.mkdir(exist_ok=True)
        methods=list(winners.values())+[spec('v70_rk2_6',grids[6],'fixed',stage=.75),
                                      spec('v55_midpoint_6',grids[6],'fixed',stage=.5),
                                      spec('v55_midpoint_8',grids[8],'fixed',stage=.5)]
        rows=[evaluate(directory,field,feature,metric,method,device,dict(cfg,fid_n=confirm_n),CONFIRM_SEED) for method in methods]
        # CSV uses a readable JSON string for the recorded selected-stage histogram.
        write_csv(output/'confirm_metrics.csv',[dict(row,stage_distribution=json.dumps(row['stage_distribution'])) for row in rows])
        by={row['name']:row for row in rows}
        contrasts=[(f'adaptive_{nfe}',f'{ref}_{nfe}') for nfe in (6,8) for ref in ('fixed','random_mix','shuffled','mean_stage')]
        contrasts.extend([('adaptive_6','fixed_8'),('adaptive_6','adaptive_8'),('adaptive_6','v70_rk2_6'),('fixed_6','v55_midpoint_8')])
        write_csv(output/'comparison.csv',[{'method':a,'reference':b,'fid_delta':by[a]['fid']-by[b]['fid']} for a,b in contrasts])
        for row in rows:
            log(f'{row["name"]}: independent score {row["fid"]:.5f}')
        for nfe in (6,8):
            a,b=by[f'adaptive_{nfe}'],by[f'shuffled_{nfe}']
            assert a['stage_distribution']==b['stage_distribution'], 'Shuffled control must preserve marginal stage distribution.'
        raw,summaries=[],[]
        for label,left,right in [('adaptive_6_vs_fixed_6',winners['adaptive_6'],winners['fixed_6']),
                                 ('adaptive_8_vs_fixed_8',winners['adaptive_8'],winners['fixed_8']),
                                 ('adaptive_6_vs_fixed_8',winners['adaptive_6'],winners['fixed_8'])]:
            details,summary=benchmark(label,left,right,field,device,cfg,blocks)
            raw.extend(details)
            summaries.append(summary)
            log(f'{label}: paired reduction {summary["median_paired_reduction_pct"]:.2f}%')
        write_csv(output/'timing_raw.csv',raw)
        write_csv(output/'timing_summary.csv',summaries)
    pack(output)


if __name__=='__main__':
    main()
