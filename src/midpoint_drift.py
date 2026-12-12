"""Refine endpoint-drift routing and verify 50k-sample FID with matched shuffles."""
import argparse
from collections import Counter
import csv
import hashlib
import io
from itertools import combinations_with_replacement
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from followup import atomic_json, freeze, load_baseline, log, read_json, rig
from midpoint_adaptive import prefix, complete, collect_panel, benchmark
from midpoint_search import smoke_run
from quality import sha
from reporting import write_csv
from study import sync


SCREEN_SEED = 202677
CONFIRM_SEEDS = (202680, 202681, 202682, 202683, 202684)
TIMING_SEED = 202685
STAGES = tuple(round(.65 + .025 * i, 3) for i in range(13))
PARTITIONS = ((.25,), (.5,), (.75,), (1/3, 2/3), (.25,.5,.75))
SHIFTS = (1, 7, 13)


def policy(name, grid, stages, cuts=(), shift=0):
    if len(stages)!=len(cuts)+1 or any(not .3<=c<1 for c in stages):
        raise ValueError('Invalid RK2 stage policy.')
    if any(b<a for a,b in zip(cuts,cuts[1:])):
        raise ValueError('Cutpoints must be ordered.')
    return {'name':name,'solver':'drift_rk2','nfe':2*(len(grid)-1),'grid':list(grid),
            'stages':list(stages),'cuts':list(cuts),'shift':shift}


def previous_inputs(baseline, adaptive):
    cfg,protocol,checkpoint,_,_=load_baseline(baseline)
    baseline_hash=sha(baseline)
    with zipfile.ZipFile(adaptive) as archive:
        prior=json.loads(archive.read('config.json'))
        if (prior['version']!='midpoint-adaptive-v7.1' or prior['sources']['v4_sha256']!=baseline_hash
                or prior['checkpoint']!=checkpoint or prior['fid_protocol']!=protocol):
            raise ValueError('Use corresponding v4 and completed v7.1 result archives.')
        seeds=set(cfg['fid_seeds']) | {prior[key] for key in ('screen_seed','confirm_seed','timing_seed')}
        if seeds & {SCREEN_SEED,TIMING_SEED,*CONFIRM_SEEDS}:
            raise ValueError('New calibration or confirmation seed overlaps a prior evaluation.')
        rows=list(csv.DictReader(io.StringIO(archive.read('confirm_metrics.csv').decode('utf-8'))))
        winners=json.loads(archive.read('winners.json'))
        grids,old={},{}
        for nfe in (6,8):
            grid=prior['grids'][str(nfe)]
            fixed=winners[f'fixed_{nfe}']; adaptive_method=winners[f'adaptive_{nfe}']
            for method in (fixed,adaptive_method):
                if (method['grid']!=grid or method['nfe']!=nfe or not any(
                        r['name']==method['name'] and int(r['fid_n'])==10000 and int(r['fid_seed'])==prior['confirm_seed']
                        and np.isfinite(float(r['fid'])) for r in rows)):
                    raise ValueError('Missing completed prior stage-policy confirmation.')
            if adaptive_method['signal']!='endpoint_drift' or adaptive_method['low']>adaptive_method['high']:
                raise ValueError('Expected the increasing endpoint-drift policy found in v7.1.')
            grids[nfe]=grid
            old[nfe]=[policy(f'v71_fixed_{nfe}',grid,[fixed['stage']]),
                      policy(f'v71_adaptive_{nfe}',grid,[adaptive_method['low'],adaptive_method['high']],
                             [adaptive_method['threshold']])]
    return cfg,protocol,checkpoint,grids,old,{'v4_sha256':baseline_hash,'v71_sha256':sha(adaptive)}


def assign(method, drift, batch):
    cuts=np.asarray(method['cuts'],dtype=np.float32)
    stage=np.asarray(method['stages'],dtype=np.float32)[np.searchsorted(cuts,drift,side='left')]
    if method['shift']:
        stage=np.concatenate([np.roll(stage[i:i+batch],method['shift']) for i in range(0,len(stage),batch)])
    return stage


@torch.inference_mode()
def sample_policy(field,x,method,chunk):
    flexible=len(method['stages'])>1
    state,k1,signals=prefix(field,x,method['grid'],chunk,flexible)
    if flexible:
        cuts=torch.as_tensor(method['cuts'],device=x.device,dtype=x.dtype)
        choices=torch.as_tensor(method['stages'],device=x.device,dtype=x.dtype)
        stage=choices[torch.bucketize(signals[:,3].contiguous(),cuts,right=False)]
        if method['shift']:
            stage=stage.roll(method['shift'])
    else:
        stage=method['stages'][0]
    return complete(field,state,k1,method['grid'],stage,chunk)


def select_features(features, stages, assignments):
    available=np.asarray(stages,dtype=np.float32)
    indices=np.searchsorted(available,assignments)
    if np.any(indices>=len(available)) or not np.array_equal(available[indices],assignments):
        raise ValueError('Policy uses a stage missing from the panel.')
    return features[indices,np.arange(len(assignments))]


def score_methods(directory,metric,features,drift,grid,batch,old):
    path=directory/'policies.json'
    if path.exists():
        return read_json(path)
    nfe=2*(len(grid)-1)
    rows=[]
    score_cache={}

    def score(method,branch):
        chosen=assign(method,drift,batch)
        key=hashlib.sha256(chosen.tobytes()).digest()
        start=time.perf_counter()
        if key not in score_cache:
            score_cache[key]=float(metric(select_features(features,STAGES,chosen)))
        row={'branch':branch,'fid':score_cache[key],'fid_seconds':time.perf_counter()-start,
             'mean_stage':float(chosen.mean(dtype=np.float64)),'method':method}
        rows.append(row)
        return row

    fixed=[score(policy(f'fixed_{nfe}_{c:g}',grid,[c]),'fixed') for c in STAGES]
    top=sorted(fixed,key=lambda r:r['fid'])[:5]
    stage_choices=sorted({r['method']['stages'][0] for r in top} | {c for c in old[1]['stages'] if c in STAGES})
    adaptive,mixed=[],[]
    for partition in PARTITIONS:
        cuts=np.asarray(np.quantile(drift,partition),dtype=np.float32).tolist()
        for stages in combinations_with_replacement(stage_choices,len(cuts)+1):
            if stages[0]==stages[-1]:
                continue
            name=f'p{len(cuts)+1}_{len(adaptive)}'
            method=policy(name,grid,stages,cuts)
            adaptive.append(score(method,'adaptive'))
            mixed.append(score(dict(method,name=name+'_mix',shift=7),'mixed'))
        log(f'{nfe} NFE policy search: {len(adaptive)} adaptive and {len(mixed)} matched-distribution mixed rules')
    winners={key:min(items,key=lambda r:r['fid']) for key,items in [('fixed',fixed),('adaptive',adaptive),('mixed',mixed)]}
    result={'stage_choices':stage_choices,'rows':rows,'unique_fid_queries':len(score_cache),'winners':winners}
    atomic_json(path,result)
    return result


def merge_moments(old_n,old_mean,old_m2,n,mean,m2):
    if old_n==0:
        return mean,m2
    delta=mean-old_mean
    total=old_n+n
    return old_mean+delta*(n/total),old_m2+m2+np.outer(delta,delta)*(old_n*n/total)


def moments(features):
    return features.mean(axis=0,dtype=np.float64),np.cov(features,rowvar=False)*(len(features)-1)


@torch.inference_mode()
def confirm_block(field,feature,metric,device,cfg,methods,seed,total,audit=True):
    grid=methods[0]['grid']
    nfe=methods[0]['nfe']
    stages=sorted({c for method in methods for c in method['stages']})
    batch,chunk=cfg['fid_batch'],cfg['chunk']
    rng=torch.Generator(device='cpu').manual_seed(seed)
    warmup=min(batch,total) if cfg['warmup'] else 0
    started=time.perf_counter()
    if warmup:
        state,k1,_=prefix(field,torch.zeros((warmup,3072),device=device),grid,chunk)
        for stage in stages:
            complete(field,state,k1,grid,stage,chunk)
        sync(device)
    panel=None
    counts=[Counter() for _ in methods]
    audit_result={}
    for offset in range(0,total,batch):
        n=min(batch,total-offset)
        noise=torch.randn((n,3072),generator=rng).to(device)
        state,k1,signals=prefix(field,noise,grid,chunk)
        drift=signals[:,3].cpu().numpy()
        candidates=[]
        outputs=[]
        for stage in stages:
            images=complete(field,state,k1,grid,stage,chunk)
            if not torch.isfinite(images).all():
                raise FloatingPointError('Nonfinite image from candidate stage.')
            if audit and offset==0:
                outputs.append(images)
            pixels=(images.reshape(-1,3,32,32)*127.5+128).clamp(0,255).to(torch.uint8)
            candidates.append(feature(pixels).detach().float().cpu().numpy())
        features=np.stack(candidates)
        if panel is None:
            panel=[np.empty((total,features.shape[-1]),dtype=np.float32) for _ in methods]
        for i,method in enumerate(methods):
            chosen=assign(method,drift,batch)
            panel[i][offset:offset+n]=select_features(features,stages,chosen)
            values,occurrences=np.unique(chosen,return_counts=True)
            counts[i].update({f'{float(v):.7g}':int(c) for v,c in zip(values,occurrences)})
            if audit and offset==0 and method['name'].startswith('adaptive_'):
                indices=np.searchsorted(np.asarray(stages,dtype=np.float32),chosen)
                gathered=torch.stack(outputs)[torch.as_tensor(indices,device=device),torch.arange(n,device=device)]
                actual=sample_policy(field,noise,method,chunk)
                max_error=float((gathered-actual).abs().max())
                if max_error>1e-3:
                    raise ValueError(f'Mixed-time inference and shared panel differ: {max_error}')
                audit_result={'method':method['name'],'samples':n,'max_abs_image_error':max_error,
                              'extra_network_calls':n*nfe}
        if offset//batch%64==0 or offset+n==total:
            log(f'{nfe} NFE confirm seed {seed}: {offset+n}/{total} images, {len(stages)} stage outputs')
    assert panel is not None and all(sum(c.values())==total for c in counts)
    by=dict(zip((m['name'] for m in methods),counts))
    for shift in SHIFTS:
        assert by[f'adaptive_{nfe}']==by[f'shuffle{shift}_{nfe}']
    assert by[f'v71_adaptive_{nfe}']==by[f'v71_shuffle_{nfe}']
    means,m2s,rows=[],[],[]
    for method,features,count in zip(methods,panel,counts):
        mean,m2=moments(features)
        means.append(mean)
        m2s.append(m2)
        rows.append({'name':method['name'],'nfe':nfe,'fid':metric.moments_distance(mean,m2/(total-1)),
                     'fid_n':total,'seed':seed,'stage_distribution':json.dumps(dict(count),sort_keys=True)})
    cost={'nfe':nfe,'seed':seed,'samples':total,'evaluated_stages':stages,'stage_count':len(stages),
          'network_calls':(total+warmup)*(nfe-1+len(stages)),'audit':audit_result,'seconds':time.perf_counter()-started}
    return np.stack(means),np.stack(m2s),rows,counts,cost


def confirm(directory,field,feature,metric,device,cfg,methods,seeds,block_n):
    directory.mkdir(exist_ok=True)
    path=directory/'moments.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['meta'].item())); mean=z['mean']; m2=z['m2']
        if meta['methods']!=methods or meta['seeds']!=list(seeds) or meta['block_n']!=block_n:
            raise ValueError('Confirmation cache does not match frozen methods.')
    else:
        meta={'methods':methods,'seeds':list(seeds),'block_n':block_n,'completed':0,'rows':[],'costs':[],
              'counts':[{} for _ in methods]}
        mean=m2=None
    for block in range(meta['completed'],len(seeds)):
        new_mean,new_m2,rows,counts,cost=confirm_block(field,feature,metric,device,cfg,methods,seeds[block],block_n,block==0)
        if block==0:
            mean,m2=new_mean,new_m2
        else:
            for i in range(len(methods)):
                mean[i],m2[i]=merge_moments(block*block_n,mean[i],m2[i],block_n,new_mean[i],new_m2[i])
        meta['rows'].extend(rows)
        meta['costs'].append(cost)
        for previous,count in zip(meta['counts'],counts):
            for stage,n in count.items():
                previous[stage]=previous.get(stage,0)+n
        meta['completed']=block+1
        temp=directory/'moments.npz.tmp'
        with temp.open('wb') as out:
            np.savez(out,mean=mean,m2=m2,meta=np.asarray(json.dumps(meta)))
        temp.replace(path)
        log(f'Completed independent block {block+1}/{len(seeds)}')
    total=block_n*len(seeds)
    rows=[]
    for i,method in enumerate(methods):
        row={'name':method['name'],'nfe':method['nfe'],'fid':metric.moments_distance(mean[i],m2[i]/(total-1)),
             'fid_n':total,'stage_distribution':json.dumps(meta['counts'][i],sort_keys=True)}
        rows.append(row)
        log(f'{row["name"]}: overall independent FID {row["fid"]:.5f}')
    return rows,meta['rows'],meta['costs']


def self_check(device,grids):
    rng=np.random.default_rng(923)
    a=rng.normal(size=(160,7)); b=rng.normal(size=(45,7))
    mu,m2=moments(a); nmu,nm2=moments(b)
    merged_mu,merged_m2=merge_moments(len(a),mu,m2,len(b),nmu,nm2)
    expected_mu,expected_m2=moments(np.concatenate((a,b)))
    np.testing.assert_allclose(merged_mu,expected_mu,atol=1e-12)
    np.testing.assert_allclose(merged_m2,expected_m2,atol=1e-10)
    x=torch.randn((7,3072),generator=torch.Generator().manual_seed(411)).to(device)
    calls=[0]
    def field(x,t):
        calls[0]+=len(x)
        return .3*torch.sin(x+(t[:,None] if torch.is_tensor(t) else t))+.1*x
    for nfe,grid in grids.items():
        state,k1,signals=prefix(field,x,grid,3)
        drift=signals[:,3].cpu().numpy()
        cuts=np.quantile(drift,[.25,.5,.75]).astype(np.float32).tolist()
        method=policy('check',grid,[.7,.75,.8,.85],cuts)
        chosen=assign(method,drift,len(x))
        stages=sorted(set(method['stages']))
        candidates=np.stack([complete(field,state,k1,grid,stage,3).cpu().numpy() for stage in stages])
        expected=select_features(candidates,stages,chosen)
        calls[0]=0
        output=sample_policy(field,x,method,3)
        assert calls[0]==nfe*len(x)
        np.testing.assert_allclose(output.cpu().numpy(),expected,atol=2e-6,rtol=1e-6)
        shuffled=assign(dict(method,shift=1),drift,len(x))
        np.testing.assert_array_equal(np.sort(chosen),np.sort(shuffled))


def pack(output):
    target=output/'fm-midpoint-drift-results.zip'
    temp=output/'.fm-midpoint-drift-results.zip.tmp'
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
    p.add_argument('--adaptive',type=Path,default=Path('fm-midpoint-adaptive/fm-midpoint-adaptive-results.zip'))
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
        old={nfe:[policy(f'v71_fixed_{nfe}',grid,[.8]),policy(f'v71_adaptive_{nfe}',grid,[.75,.85],[.03])] for nfe,grid in grids.items()}
    else:
        cfg,protocol,checkpoint,grids,old,sources=previous_inputs(args.baseline,args.adaptive)
    device=torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable.')
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    if device.type=='cuda':
        torch.backends.cudnn.allow_tf32=False
    self_check(device,grids)
    screen_n,block_n,seeds,blocks=(96,40,CONFIRM_SEEDS[:2],2) if smoke else (4096,10000,CONFIRM_SEEDS,20)
    output=args.out or Path('fm-midpoint-drift-smoke' if smoke else 'fm-midpoint-drift')
    output.mkdir(parents=True,exist_ok=True)
    winners_path=output/'winners.json'
    if args.stage=='confirm' and not winners_path.exists():
        p.error('Run screen first and reuse the same output directory.')
    freeze(output/'config.json',{'version':'midpoint-drift-v7.2','sources':sources,'checkpoint':checkpoint,'fid_protocol':protocol,
           'grids':{str(k):v for k,v in grids.items()},'old':{str(k):v for k,v in old.items()},
           'stages':list(STAGES),'partitions':[list(p) for p in PARTITIONS],'shifts':list(SHIFTS),
           'screen_seed':SCREEN_SEED,'confirm_seeds':list(seeds),'timing_seed':TIMING_SEED,
           'screen_n':screen_n,'confirm_block_n':block_n,'timing_blocks':blocks,
           'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,'device':str(device),
                      'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                      'dtype':cfg['dtype'],'fid_batch':cfg['fid_batch'],'chunk':cfg['chunk'],'warmup':cfg['warmup']}})
    base_field,feature,metric=rig(cfg,protocol,checkpoint,args,device)
    field=(lambda x,t:base_field(x,t[:,None] if torch.is_tensor(t) else t)) if smoke else base_field
    if args.stage!='confirm':
        winners,costs,all_rows={},{},[]
        for nfe,grid in grids.items():
            directory=output/f'panel_{nfe}'
            features,signals,meta=collect_panel(directory,field,feature,device,dict(cfg,fid_n=screen_n),grid,STAGES,SCREEN_SEED)
            result=score_methods(directory,metric,features,signals[:,3],grid,cfg['fid_batch'],old[nfe])
            winners[str(nfe)]={branch:dict(row['method'],name=f'{branch}_{nfe}') for branch,row in result['winners'].items()}
            for row in result['rows']:
                all_rows.append({'nfe':nfe,'branch':row['branch'],'fid':row['fid'],'mean_stage':row['mean_stage'],
                                 'stages':json.dumps(row['method']['stages']),'cuts':json.dumps(row['method']['cuts']),
                                 'fid_seconds':row['fid_seconds']})
            costs[str(nfe)]={**meta,'unique_fid_queries':result['unique_fid_queries'],
                             'fid_seconds':sum(row['fid_seconds'] for row in result['rows'])}
            for branch,row in result['winners'].items():
                log(f'{nfe} NFE {branch}: FID {row["fid"]:.5f}; stages={row["method"]["stages"]}')
            del features,signals
        atomic_json(winners_path,winners)
        write_csv(output/'screen_metrics.csv',all_rows)
        write_csv(output/'screen_costs.csv',list(costs.values()))
    if args.stage!='screen':
        winners=read_json(winners_path)
        all_rows,block_rows,costs=[],[],[]
        for nfe in (6,8):
            group=winners[str(nfe)]
            methods=list(group.values())+[dict(group['adaptive'],name=f'shuffle{shift}_{nfe}',shift=shift) for shift in SHIFTS]+old[nfe]
            methods.append(dict(old[nfe][1],name=f'v71_shuffle_{nfe}',shift=1))
            rows,blocks_rows,group_costs=confirm(output/f'confirm_{nfe}',field,feature,metric,device,cfg,methods,seeds,block_n)
            all_rows.extend(rows); block_rows.extend(blocks_rows); costs.extend(group_costs)
        write_csv(output/'confirm_metrics.csv',all_rows)
        write_csv(output/'block_metrics.csv',block_rows)
        atomic_json(output/'confirm_costs.json',costs)
        by={r['name']:r['fid'] for r in all_rows}
        pairs=[(f'adaptive_{nfe}',f'{ref}_{nfe}') for nfe in (6,8) for ref in ('fixed','mixed','shuffle1','shuffle7','shuffle13','v71_adaptive')]
        pairs.extend((f'v71_adaptive_{nfe}',f'v71_shuffle_{nfe}') for nfe in (6,8))
        pairs.extend([('adaptive_6','adaptive_8'),('adaptive_6','fixed_8')])
        write_csv(output/'comparison.csv',[{'method':a,'reference':b,'fid_delta':by[a]-by[b]} for a,b in pairs])
        by_block={(r['name'],r['seed']):r['fid'] for r in block_rows}
        write_csv(output/'block_comparison.csv',[{'method':a,'reference':b,'seed':seed,'fid_delta':by_block[a,seed]-by_block[b,seed]}
                                                for a,b in pairs for seed in seeds])
        raw,summaries=[],[]
        for label,left,right in [('adaptive6_vs_fixed6',winners['6']['adaptive'],winners['6']['fixed']),
                                 ('adaptive8_vs_fixed8',winners['8']['adaptive'],winners['8']['fixed']),
                                 ('adaptive6_vs_fixed8',winners['6']['adaptive'],winners['8']['fixed'])]:
            details,summary=benchmark(label,left,right,field,device,cfg,blocks,sampler=sample_policy,seed=TIMING_SEED)
            raw.extend(details); summaries.append(summary)
        write_csv(output/'timing_raw.csv',raw)
        write_csv(output/'timing_summary.csv',summaries)
    pack(output)


if __name__=='__main__':
    main()
