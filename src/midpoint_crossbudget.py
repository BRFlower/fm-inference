"""Unconditional cross-NFE mixture frontier at fractional average budgets."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
from scipy.optimize import minimize

from followup import atomic_json, freeze, load_baseline, log, read_json, rig
from midpoint_adaptive import benchmark
from midpoint_frontier import sample_policy, evaluate as evaluate_router
from midpoint_router import ROUTES, fid_and_covariance_gradient
from midpoint_search import smoke_run
from quality import fid_job, sha, Distance
from reporting import write_csv
from study import sync


TRAIN_SEED, SELECT_SEED, PILOT_SEED, FULL_SEED, TIMING_SEED = 202695, 202696, 202697, 202698, 202699
BUDGETS = (5.8,5.9,6.,6.025,6.05,6.075,6.1,6.15,6.2,6.3,6.5,7.)
SELECT_ASSIGN_SEEDS = (921,922)
PILOT_ASSIGN_SEED, FULL_ASSIGN_SEED = 923,924


def previous_inputs(baseline, frontier):
    cfg,protocol,checkpoint,_,_=load_baseline(baseline)
    baseline_hash=sha(baseline)
    with zipfile.ZipFile(frontier) as z:
        prior=json.loads(z.read('config.json')); status=json.loads(z.read('status.json'))
        if (prior['version']!='midpoint-frontier-v8.1' or prior['sources']['v4_sha256']!=baseline_hash
                or prior['checkpoint']!=checkpoint or prior['fid_protocol']!=protocol or not status['full_confirmation']):
            raise ValueError('Use matching v4 and completed 50k v8.1 results.')
        used=set(cfg['fid_seeds'])|{v for k,v in prior.items() if k.endswith('_seed')}
        if used & {TRAIN_SEED,SELECT_SEED,PILOT_SEED,FULL_SEED,TIMING_SEED}:
            raise ValueError('New seeds overlap earlier evaluations.')
        winners=json.loads(z.read('winners.json'))
        rows=list(csv.DictReader(io.StringIO(z.read('full_metrics.csv').decode('utf-8'))))
        router=next(m for m in prior['references'] if m['name']=='router_6')
        fixed=[winners[str(nfe)] for nfe in (5,6,7,8)]
        for method in [router,*fixed]:
            if not any(r['name']==method['name'] and int(r['fid_n'])==50000 and np.isfinite(float(r['fid'])) for r in rows):
                raise ValueError('Missing prior independent 50k outcome.')
        # Expand the original unconditional 6-NFE mixture into its actual primitive routes.
        mix=next(m for m in prior['references'] if m['name']=='mixture_6')
        routes=sorted(set(router['shortlist'])|set(mix['shortlist']))
        primitives=fixed+[{'name':f'fixed_route_{i}','kind':'fixed','nfe':6,'route':i,'t1':router['t1']} for i in routes]
        probability=np.exp(np.asarray(mix['bias'])-max(mix['bias'])); probability/=probability.sum()
        points=(np.arange(cfg['fid_batch'])+.5)/cfg['fid_batch']
        chosen=np.asarray(mix['shortlist'])[np.searchsorted(np.cumsum(probability),points)]
        historical_weights=[0.]*len(fixed)+[float(np.mean(chosen==i)) for i in routes]
    return cfg,protocol,checkpoint,primitives,router,historical_weights,{'v4_sha256':baseline_hash,'v81_sha256':sha(frontier)}


def noise_panel(total,batch,seed):
    rng=torch.Generator(device='cpu').manual_seed(seed)
    return torch.cat([torch.randn((min(batch,total-off),3072),generator=rng) for off in range(0,total,batch)])


def assign(weights,total,seed):
    """Noise-independent, balanced route assignments with exact integer sample counts."""
    w=np.asarray(weights,dtype=np.float64)
    w=np.maximum(w,0); w=w/w.sum()
    ideal=w*total; counts=np.floor(ideal).astype(int)
    for i in np.argsort(-(ideal-counts))[:total-counts.sum()]: counts[i]+=1
    labels=np.repeat(np.arange(len(w)),counts)
    return np.random.default_rng(seed).permutation(labels)


def collect_panel(directory,field,feature,metric,device,cfg,methods,total,seed):
    directory.mkdir(exist_ok=True)
    arrays=[]; rows=[]
    for index,method in enumerate(methods):
        path=directory/f'{index:02d}.npy'; meta=directory/f'{index:02d}.json'
        if path.exists() and meta.exists():
            panel=np.load(path,allow_pickle=False); row=read_json(meta)
            if len(panel)!=total or row['fid_seed']!=seed: raise ValueError('Panel cache mismatch.')
            log(f'Reused {method["name"]} panel {seed}')
        else:
            parts=[]
            def capture(images):
                out=feature(images); parts.append(out.detach().float().cpu().numpy()); return out
            job=dict(method,grid=method.get('grid',[0.,1.]))
            row=fid_job(field,capture,metric,job,device,dict(cfg,fid_n=total),seed,log,sampler=sample_policy)
            panel=np.concatenate(parts)
            temp=path.with_suffix('.npy.tmp')
            with temp.open('wb') as out: np.save(out,panel,allow_pickle=False)
            temp.replace(path); atomic_json(meta,row)
        arrays.append(panel); rows.append({'name':method['name'],'nfe':method['nfe'],**row})
    return np.stack(arrays),rows


class MixtureMoments:
    """FID of a population mixture of the empirical route distributions."""
    def __init__(self,features,metric):
        self.n=features.shape[1]; self.metric=metric
        self.means=np.stack([f.mean(axis=0,dtype=np.float64) for f in features])
        self.raw=np.stack([np.cov(f,rowvar=False)*(self.n-1)/self.n+np.outer(mu,mu)
                           for f,mu in zip(features,self.means)])

    def objective(self,weights):
        mean=weights@self.means
        raw=np.einsum('i,ijk->jk',weights,self.raw)
        cov=(raw-np.outer(mean,mean))*self.n/(self.n-1)
        fid,g,_=fid_and_covariance_gradient(self.metric,torch.from_numpy(mean),torch.from_numpy(cov))
        grad=2*self.means@(mean-self.metric.mu)+self.n/(self.n-1)*(np.einsum('ijk,jk->i',self.raw,g)-2*self.means@(g@mean))
        return fid,grad


def feasible_vertices(costs,budget):
    vertices=[]
    for i,ci in enumerate(costs):
        if ci<=budget+1e-12:
            w=np.zeros(len(costs)); w[i]=1.; vertices.append(w)
        for j,cj in enumerate(costs):
            if ci<budget<cj:
                w=np.zeros(len(costs)); w[j]=(budget-ci)/(cj-ci); w[i]=1-w[j]; vertices.append(w)
    return vertices


def mixture_optimize(train,selection,metric,methods,historical_weights,output):
    path=output/'selection.json'
    if path.exists(): return read_json(path)
    costs=np.asarray([m['nfe'] for m in methods],dtype=np.float64)
    model=MixtureMoments(train,metric)
    # Same frozen primitive panel for all budgets. Evaluate actual hard mixtures on a separate panel.
    hard_cache={}; selected=[]; all_rows=[]
    start=time.perf_counter()
    previous=None
    for budget in BUDGETS:
        vertices=feasible_vertices(costs,budget)
        init=previous if previous is not None and previous@costs<=budget+1e-8 else vertices[0]
        opt=minimize(model.objective,init,jac=True,method='SLSQP',bounds=[(0.,1.)]*len(costs),
                     constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},
                                  {'type':'ineq','fun':lambda w,b=budget:b-w@costs,'jac':lambda w:-costs}],
                     options={'maxiter':40,'ftol':1e-7})
        w=np.maximum(opt.x,0); w/=w.sum()
        candidates=vertices[:]
        if np.asarray(historical_weights)@costs<=budget+1e-8:
            candidates.append(np.asarray(historical_weights))
        if w@costs<=budget+1e-6:
            candidates.append(w); previous=w
        if previous is not None and previous@costs<=budget+1e-6: candidates.append(previous)
        rows=[]; seen=set()
        for candidate in candidates:
            key=tuple(np.round(candidate,9));
            if key in seen: continue
            seen.add(key)
            if key not in hard_cache:
                values=[]
                for seed in SELECT_ASSIGN_SEEDS:
                    chosen=assign(candidate,selection.shape[1],seed)
                    values.append(float(metric(selection[chosen,np.arange(len(chosen))])))
                hard_cache[key]=values
            scores=hard_cache[key]
            rows.append({'budget':budget,'weights':candidate.tolist(),'expected_nfe':float(candidate@costs),
                         'select_fids':scores,'select_fid_mean':float(np.mean(scores))})
        winner=min(rows,key=lambda r:r['select_fid_mean'])
        selected.append(dict(winner,name=f'mix_{budget:g}'))
        all_rows.append({'budget':budget,'optimizer_success':bool(opt.success),'optimizer_message':str(opt.message),
                         'optimizer_relaxed_fid':float(opt.fun),'candidates':rows})
        log(f'Average NFE {budget:g}: best actual selection FID {winner["select_fid_mean"]:.5f}; {len(rows)} candidates')
    result={'selected':selected,'all_rows':all_rows,'unique_hard_mixtures':len(hard_cache),'seconds':time.perf_counter()-start}
    atomic_json(path,result); return result


@torch.inference_mode()
def generate_mixture(directory,field,feature,metric,device,cfg,methods,policy,total,seed,assignment_seed,full=False):
    directory.mkdir(exist_ok=True)
    batch,chunk=cfg['fid_batch'],cfg['chunk']; labels=assign(policy['weights'],total,assignment_seed)
    key=hashlib.sha256(labels.tobytes()).hexdigest()[:24]
    path=directory/f'{key}.json'
    if path.exists():
        row=read_json(path)
        return dict(row,name=policy['name'],budget=policy['budget'],weights=policy['weights'])
    noise=noise_panel(total,batch,seed)
    counts=np.bincount(labels,minlength=len(methods)); generated=None
    gen_seconds=feature_seconds=0.; warmup_calls=0
    for index,method in enumerate(methods):
        ids=np.flatnonzero(labels==index)
        if not len(ids): continue
        if cfg['warmup']:
            n=min(batch,len(ids)); sample_policy(field,torch.zeros((n,3072),device=device),method,chunk)
            sync(device); warmup_calls+=n*method['nfe']
        for off in range(0,len(ids),batch):
            positions=ids[off:off+batch]
            x=noise[torch.from_numpy(positions)].to(device)
            sync(device); begin=time.perf_counter()
            y=sample_policy(field,x,method,chunk)
            sync(device); gen_seconds+=time.perf_counter()-begin
            if not torch.isfinite(y).all(): raise FloatingPointError('Nonfinite grouped sample.')
            begin=time.perf_counter()
            pixels=(y.reshape(-1,3,32,32)*127.5+128).clamp(0,255).to(torch.uint8)
            out=feature(pixels).detach().float().cpu().numpy(); sync(device)
            feature_seconds+=time.perf_counter()-begin
            if generated is None: generated=np.empty((total,out.shape[1]),np.float32)
            generated[positions]=out
        log(f'{policy["name"]} {method["name"]}: {len(ids)} images')
    calls=int(counts@np.asarray([m['nfe'] for m in methods])); start=time.perf_counter()
    result={'name':policy['name'],'budget':policy['budget'],'fid':float(metric(generated)),'fid_n':total,'seed':seed,
            'assignment_seed':assignment_seed,'realized_average_nfe':calls/total,'network_calls':calls,
            'warmup_network_calls':warmup_calls,'generation_seconds':gen_seconds,'generation_ms_per_image':gen_seconds*1000/total,
            'feature_seconds':feature_seconds,'fid_seconds':time.perf_counter()-start,'counts':counts.tolist(),'weights':policy['weights']}
    if full: result['block_fids']=[float(metric(part)) for part in np.array_split(generated,5)]
    atomic_json(path,result); log(f'{policy["name"]}: FID {result["fid"]:.5f}; actual average NFE {result["realized_average_nfe"]:.5f}')
    return result


def choose_full(pilot,router_fid):
    # Always test exact mean 6. Add the two closest costs in quality on each side; final samples are fresh.
    anchors=[r for r in pilot if r['budget']==6.]
    selected={r['name'] for r in anchors}
    seen={tuple(r['counts']) for r in anchors}
    for sign in (-1,1):
        group=[r for r in pilot if sign*(r['fid']-router_fid)>=0]
        added=0
        for r in sorted(group,key=lambda r:abs(r['fid']-router_fid)):
            key=tuple(r['counts'])
            if key in seen: continue
            seen.add(key); selected.add(r['name']); added+=1
            if added==2: break
    return [r['name'] for r in pilot if r['name'] in selected]


def summarize(output,stage,rows,router,timing):
    ratios=np.array([1/(1-r['median_paired_reduction_pct']/100) for r in timing])
    points=[]
    for row in rows:
        proportions=np.asarray(row['counts'])/row['fid_n']
        paired_ratio=float(proportions@ratios)
        points.append({'name':row['name'],'average_nfe':row['realized_average_nfe'],'fid':row['fid'],'fid_n':row['fid_n'],
                       'grouped_ms_per_image':row['generation_ms_per_image'],'paired_weighted_latency_ratio':paired_ratio,
                       'router_latency_reduction_pct':100*(1-1/paired_ratio)})
    write_csv(output/f'{stage}_frontier.csv',points)
    matches=[]
    for offset in (-.2,-.1,0.,.05,.1,.2,.4):
        target=router['fid']+offset
        eligible=[p for p in points if p['fid']<=target]
        best=min(eligible,key=lambda p:p['paired_weighted_latency_ratio']) if eligible else None
        matches.append({'router_fid':router['fid'],'target_fid':target,'offset':offset,'router_meets_target':offset>=0,
                        'baseline':best['name'] if best else None,'baseline_fid':best['fid'] if best else None,
                        'baseline_average_nfe':best['average_nfe'] if best else None,
                        'estimated_paired_latency_reduction_pct':best['router_latency_reduction_pct'] if best and offset>=0 else None,
                        'grouped_measured_reduction_pct':100*(1-router['generation_ms_per_image']/best['grouped_ms_per_image']) if best and offset>=0 else None})
    write_csv(output/f'{stage}_quality_match.csv',matches)


def self_check():
    rng=np.random.default_rng(9)
    f=rng.normal(size=(3,60,5)); a=rng.normal(size=(5,5)); metric=Distance(rng.normal(size=5),a@a.T+np.eye(5))
    model=MixtureMoments(f,metric); w=np.array([.2,.3,.5]); d=np.array([.5,-.8,.3]); eps=1e-5
    value,g=model.objective(w)
    numeric=(model.objective(w+eps*d)[0]-model.objective(w-eps*d)[0])/(2*eps)
    np.testing.assert_allclose(g@d,numeric,atol=1e-7,rtol=1e-6)
    for i in range(3): np.testing.assert_allclose(model.objective(np.eye(3)[i])[0],metric(f[i]),atol=1e-10)
    costs=np.array([5.,6.,7.]); vertices=feasible_vertices(costs,6.05)
    assert all(abs(v.sum()-1)<1e-12 and v@costs<=6.05+1e-12 for v in vertices)
    labels=assign([.3,.5,.2],100,7); np.testing.assert_array_equal(np.bincount(labels),[30,50,20])
    return {'gradient':True,'fixed_moments':True,'mixture_cost_constraints':True,'balanced_assignment':True}


def pack(output):
    target=output/'fm-midpoint-crossbudget-results.zip'; temp=output/'.fm-midpoint-crossbudget-results.zip.tmp'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file() and p.suffix in ('.json','.csv'): z.write(p,p.relative_to(output))
    temp.replace(target); log(f'RESULTS_READY {target.resolve()}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('run','screen','confirm','smoke'))
    parser.add_argument('--baseline',type=Path,default=Path('fm-v4-pilot/fm-v4-results.zip'))
    parser.add_argument('--frontier',type=Path,default=Path('fm-midpoint-frontier/fm-midpoint-frontier-results.zip'))
    parser.add_argument('--out',type=Path); parser.add_argument('--device')
    parser.add_argument('--checkpoint-dir',type=Path,default=Path('fm-checkpoints')); parser.add_argument('--fid-cache',type=Path,default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root',type=Path,default=Path('fm-checkpoints/cifar10')); parser.add_argument('--no-download',action='store_true')
    parser.add_argument('--pilot-only',action='store_true')
    args=parser.parse_args(); smoke=args.stage=='smoke'
    if smoke:
        cfg,protocol,checkpoint,_,sources=smoke_run()
        from midpoint_frontier import static_method
        primitives=[static_method('fixed5',[0,.4,1],[3,2]),static_method('fixed6',[0,.366,.88,1],[2]*3),
                    static_method('fixed7',[0,.366,.84,1],[3,2,2]),static_method('fixed8',[0,.366,.9,1],[3,3,2])]
        primitives.extend({'name':f'route{i}','kind':'fixed','nfe':6,'route':i,'t1':.366} for i in (1,13,17))
        router={'name':'router_6','kind':'router','nfe':6,'shortlist':[1,13],'dims':[3],'mean':[.05],'std':[.05],
                'weight':[[1.,-1.]],'bias':[0.,0.],'assignment':'argmax','shift':0,'t1':.366}
        historical_weights=[0.,0.,0.,0.,.5,.5,0.]
    else: cfg,protocol,checkpoint,primitives,router,historical_weights,sources=previous_inputs(args.baseline,args.frontier)
    device=torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type=='cuda' and not torch.cuda.is_available(): parser.error('CUDA unavailable.')
    torch.set_num_threads(cfg['cpu_threads']); torch.set_float32_matmul_precision('highest')
    if device.type=='cuda': torch.backends.cudnn.allow_tf32=False
    checks=self_check(); n,pilot_n,full_n,blocks=(40,40,80,2) if smoke else (4096,10000,50000,20)
    output=args.out or Path('fm-midpoint-crossbudget-smoke' if smoke else 'fm-midpoint-crossbudget'); output.mkdir(parents=True,exist_ok=True)
    selection_path=output/'selection.json'
    if args.stage=='confirm' and not selection_path.exists(): parser.error('Run screen first with the same --out.')
    freeze(output/'config.json',{'version':'midpoint-crossbudget-v8.2','sources':sources,'checkpoint':checkpoint,'fid_protocol':protocol,
           'primitives':primitives,'router':router,'historical_mixture_weights':historical_weights,'budgets':list(BUDGETS),'train_seed':TRAIN_SEED,'select_seed':SELECT_SEED,
           'pilot_seed':PILOT_SEED,'full_seed':FULL_SEED,'timing_seed':TIMING_SEED,'train_n':n,'select_n':n,
           'pilot_n':pilot_n,'full_n':full_n,'timing_blocks':blocks,'assignment_seeds':[*SELECT_ASSIGN_SEEDS,PILOT_ASSIGN_SEED,FULL_ASSIGN_SEED],
           'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                      'dtype':cfg['dtype'],'fid_batch':cfg['fid_batch'],'chunk':cfg['chunk'],'warmup':cfg['warmup']}})
    atomic_json(output/'self_check.json',checks)
    field,feature,metric=rig(cfg,protocol,checkpoint,args,device)
    if smoke:
        base=field; field=lambda x,t:base(x,t[:,None] if torch.is_tensor(t) else t)
    if args.stage!='confirm':
        train,tr=collect_panel(output/'train_panel',field,feature,metric,device,cfg,primitives,n,TRAIN_SEED)
        selection,sr=collect_panel(output/'select_panel',field,feature,metric,device,cfg,primitives,n,SELECT_SEED)
        atomic_json(output/'panel_metrics.json',{'train':tr,'select':sr})
        result=mixture_optimize(train,selection,metric,primitives,historical_weights,output)
        write_csv(output/'selected_mixtures.csv',[{'name':r['name'],'budget':r['budget'],'expected_nfe':r['expected_nfe'],
                  'select_fid_mean':r['select_fid_mean'],'weights':json.dumps(r['weights'])} for r in result['selected']])
        del train,selection
    if args.stage!='screen':
        policies=read_json(selection_path)['selected']
        router_pilot=evaluate_router(output/'router_pilot',field,feature,metric,router,device,dict(cfg,fid_n=pilot_n),PILOT_SEED)
        pilot=[generate_mixture(output/'pilot_cache',field,feature,metric,device,cfg,primitives,p,pilot_n,PILOT_SEED,PILOT_ASSIGN_SEED) for p in policies]
        atomic_json(output/'pilot_metrics.json',{'router':router_pilot,'mixtures':pilot})
        raw,timing=[],[]
        for method in primitives:
            details,summary=benchmark(f'router_vs_{method["name"]}',router,method,field,device,cfg,blocks,sampler=sample_policy,seed=TIMING_SEED)
            raw.extend(details); timing.append(summary)
        write_csv(output/'timing_summary.csv',timing); write_csv(output/'timing_raw.csv',raw)
        summarize(output,'pilot',pilot,router_pilot,timing)
        if not args.pilot_only:
            full_names=choose_full(pilot,router_pilot['fid']); freeze(output/'full_selection.json',full_names)
            router_full=evaluate_router(output/'router_full',field,feature,metric,router,device,dict(cfg,fid_n=full_n),FULL_SEED,True)
            full=[generate_mixture(output/'full_cache',field,feature,metric,device,cfg,primitives,p,full_n,FULL_SEED,FULL_ASSIGN_SEED,True)
                  for p in policies if p['name'] in full_names]
            atomic_json(output/'full_metrics.json',{'router':router_full,'mixtures':full})
            write_csv(output/'full_blocks.csv',[{'name':r['name'],'block':i+1,'fid':v} for r in [router_full,*full] for i,v in enumerate(r['block_fids'])])
            summarize(output,'full',full,router_full,timing)
    pack(output)


if __name__=='__main__':
    main()
