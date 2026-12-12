"""V4 schedule calibration: fixed v3 estimators and stronger direct baselines."""
import numpy as np
import torch
from numerics import velocity, euler_sample, reference_path
from lattice import candidate_pool, prefix_cost, probe_choices, matched_random_subset
from study import (timed, rms, cpu, evaluate, fit_scores, actual_scores, grid_for,
                   knot_times, local_profile, select_center, index_map, metrics)


@torch.inference_mode()
def sample(field, x, grid, chunk, solver='euler'):
    if solver=='euler': return euler_sample(field,x,grid,chunk)
    for t,s in zip(grid[:-1],grid[1:]):
        h=float(s-t); t=float(t); s=float(s)
        k1=velocity(field,x,t,chunk)
        if solver=='heun':
            k2=velocity(field,x+h*k1,s,chunk)
        elif solver=='midpoint':
            k2=velocity(field,x+.5*h*k1,t+.5*h,chunk)
        else: raise ValueError(f'Unknown solver {solver}')
        x=x+h*((k1+k2)/2 if solver=='heun' else k2)
    return x


def nfe_for(grid,solver): return (len(grid)-1)*(1 if solver=='euler' else 2)


def score(x,ref): return float(rms(cpu(x-ref)).mean())


def noise(n,seed,device):
    # CPU generator isolates samples from GPU batching and model randomness.
    return torch.randn((n,3072),generator=torch.Generator(device='cpu').manual_seed(seed)).to(device)


def family(steps, center=None):
    """Fixed nested family, ordered before any calibration score is seen."""
    u=np.linspace(0,1,steps+1)
    rows=[('uniform',u)]
    if center is not None: rows.append(('v3_center',np.asarray(center)))
    # Broad one-parameter search, then rational and symmetric shapes; include
    # both endpoint directions and values beyond the old p=1.5 boundary.
    for p in [.5,.65,.8,1.25,1.5,2.,3.]:
        rows.append((f'power_{p:g}',u**p))
    for a in [.5,2.,3.]:
        rows.append((f'rational_{a:g}',u/(a+(1-a)*u)))
    for p in [.6,1.6,2.]:
        rows.append((f'symmetric_{p:g}',u**p/(u**p+(1-u)**p)))
    for p in [.9,1.1,1.75,2.25,2.5,.4,3.5,4.]: rows.append((f'power_{p:g}',u**p))
    for a in [.35,.7,1.5,4.,.25,6.]: rows.append((f'rational_{a:g}',u/(a+(1-a)*u)))
    for p in np.linspace(.55,3.95,35): rows.append((f'fine_power_{p:.3f}',u**p))
    for a in [.35,.5,.7,1.5,2.,3.]:
        for p in [.7,1.3,2.]:
            z=u**p; rows.append((f'power_rational_{p:g}_{a:g}',z/(a+(1-a)*z)))
    unique=[]; visited=set()
    for label,g in rows:
        g=np.asarray(g,dtype=np.float64).copy(); g[0]=0.;g[-1]=1.
        key=tuple(np.round(g,14))
        if key in visited or np.any(np.diff(g)<=0): continue
        visited.add(key);unique.append((label,g))
    return unique


@torch.inference_mode()
def param_search(field,x,ref,nfe,budget,chunk,solver,center=None):
    """Spend no more than the measured v3 budget, sharing the common root for Euler."""
    rows=family(nfe if solver=='euler' else nfe//2,center if solver=='euler' else None)
    costs=1 if solver=='euler' else 0
    root=velocity(field,x,0.,chunk) if solver=='euler' else None
    scored=[]; best=None;seen=set()
    inc=nfe-1 if solver=='euler' else nfe
    max_candidates=(budget-costs)//inc
    coarse_n= min(len(rows), max(1, max_candidates-max(1,max_candidates//4)))
    u=np.linspace(0,1,nfe+1 if solver=='euler' else nfe//2+1)

    def eval_one(label,g):
        nonlocal costs,best
        g=np.asarray(g,dtype=np.float64).copy();g[0]=0.;g[-1]=1.
        key=tuple(np.round(g,14))
        if key in seen or np.any(np.diff(g)<=0) or costs+inc>budget:return False
        seen.add(key)
        if solver=='euler':
            y=x+float(g[1])*root
            for t,s in zip(g[1:-1],g[2:]): y=y+float(s-t)*velocity(field,y,float(t),chunk)
        else: y=sample(field,x,g,chunk,solver)
        val=score(y,ref); costs+=inc
        scored.append({'name':label,'grid':g.tolist(),'cal_mean_rms':val})
        if best is None or val<best['cal_mean_rms']: best=scored[-1]
        return True

    for label,g in rows[:coarse_n]:eval_one(label,g)
    # Refine the best low-dimensional family around its coarse optimum, using
    # only the calibration objective, and spend any leftover budget on fixed candidates.
    if best:
        label=best['name'];kind='power';param=1.
        if label.startswith(('power_','rational_','symmetric_')):
            kind,param=label.split('_');param=float(param)
        for factor in [.90,1.10,.80,1.20,.95,1.05,.72,1.35]:
            p=param*factor
            if kind=='power':g=u**p
            elif kind=='rational':g=u/(p+(1-p)*u)
            else:g=u**p/(u**p+(1-u)**p)
            eval_one(f'refine_{kind}_{p:.5f}',g)
            if costs+inc>budget:break
    for label,g in rows[coarse_n:]:
        if costs+inc>budget:break
        eval_one(label,g)
    if best is None: raise RuntimeError('No affordable parameter candidate')
    return best,{'nfe_per_sample':costs,'budget':budget,'candidates':len(scored),'evaluated':scored}


class PrefixCache:
    """Actual on-demand prefix computation for direct coordinate search."""
    def __init__(self,field,x,center,amplitude,chunk):
        self.field=field; self.x=x; self.times,_=knot_times(center,amplitude); self.chunk=chunk
        self.states={():x}; self.derivatives={}; self.m=len(center)-2

    def t(self,p): return float(self.times[len(p)-1,p[-1]]) if p else 0.

    @torch.inference_mode()
    def query(self,rows):
        rows=[tuple(map(int,r)) for r in rows]
        for depth in range(self.m+1):
            prefixes=sorted(set(r[:depth] for r in rows)-self.derivatives.keys())
            if not prefixes: continue
            for p in prefixes:
                if p not in self.states:
                    par=p[:-1]
                    self.states[p]=self.states[par]+(self.t(p)-self.t(par))*self.derivatives[par]
            by_digit={}
            for p in prefixes: by_digit.setdefault(p[-1] if p else 0,[]).append(p)
            for group in by_digit.values():
                out=velocity(self.field,torch.cat([self.states[p] for p in group],dim=0),self.t(group[0]),self.chunk)
                for p,v in zip(group,out.split(len(self.x))): self.derivatives[p]=v.clone()
        return torch.stack([self.states[p]+(1.-self.t(p))*self.derivatives[p] for p in rows])

    @property
    def cost(self): return len(self.derivatives)


def greedy_search(field,x,ref,pool,center,amplitude,chunk,budget):
    m=pool.shape[1]; zero=tuple([0]*m); lookup={tuple(map(int,c)):i for i,c in enumerate(pool)}
    cache=PrefixCache(field,x,center,amplitude,chunk)
    current=zero; scores={zero:score(cache.query([zero])[0],ref)}
    while True:
        new=[]; needed=set(cache.derivatives)
        for i in range(m):
            for digit in [0,1,2]:
                if digit==current[i]: continue
                c=current[:i]+(digit,)+current[i+1:]
                if c in scores or c not in lookup: continue
                additions={c[:j] for j in range(m+1)}-needed
                if len(needed)+len(additions)<=budget:
                    new.append(c);needed.update(additions)
        if not new: break
        vals=actual_scores(cache.query(new),ref)
        scores.update({r:float(v) for r,v in zip(new,vals)})
        nxt=min(scores,key=scores.get)
        if nxt==current: break
        current=nxt
    assert cache.cost==prefix_cost(np.asarray(list(scores))) and cache.cost<=budget
    return np.asarray(current),{'nfe_per_sample':cache.cost,'budget':budget,'candidates':len(scores),
                               'cal_mean_rms':scores[current]}


def method_spec(name,solver,grid,cal_cost,cal_seconds,cal_rms=None,detail=None):
    grid=np.asarray(grid,dtype=np.float64)
    assert grid[0]==0. and grid[-1]==1. and np.all(np.diff(grid)>0)
    return {'name':name,'solver':solver,'grid':grid.tolist(),'nfe':nfe_for(grid,solver),
            'calibration_nfe_per_sample_excluding_reference':int(cal_cost),'calibration_seconds_excluding_reference':float(cal_seconds),
            'cal_mean_rms':cal_rms,'details':detail or {}}


def calibrate_budget(field,cal,ref,profile,profile_time,profile_seconds,k,cfg,seed):
    device=cal.device; chunk=cfg['chunk']; a=cfg['amplitude']; uniform=np.linspace(0,1,k+1)
    (center,center_info),center_sec=timed(device,select_center,field,cal,ref,profile,profile_time,k,chunk,None)
    center_cost=center_info['nfe_per_sample']+len(profile); center_sec+=profile_seconds
    center_cal=center_info['scores'][center_info['selected']]
    pool=candidate_pool(k,cfg['candidate_cap'],seed+1000*k)
    rows,single,pair=probe_choices(k,max_distance=1); one=rows[:1+len(single)]
    (unary_end,unary_cost),unary_time=timed(device,evaluate,field,cal,one,center,a,chunk)
    preds,fit_time=timed(device,fit_scores,unary_end,ref,single,pair,center,a,pool,False)
    u_time=unary_time+fit_time; ids=index_map(pool,one); single_truth=actual_scores(unary_end,ref)
    selected={key:int(val.argmin()) for key,val in preds.items()}
    proposals=np.unique(np.concatenate([np.argsort(preds[key],kind='stable')[:cfg['rerank_top']]
                                        for key in ('unary_even','unary_odd_even')]))
    extra_ids=np.setdiff1d(proposals,ids); measured={int(i):float(y) for i,y in zip(ids,single_truth)}
    extra_cost=0; extra_time=0.
    if len(extra_ids):
        (outs,extra_cost),extra_time=timed(device,evaluate,field,cal,pool[extra_ids],center,a,chunk)
        measured.update({int(i):float(y) for i,y in zip(extra_ids,actual_scores(outs,ref))}); del outs
    rerank_idx=min(measured,key=measured.get); rerank_cost=unary_cost+extra_cost; total_cost=center_cost+rerank_cost
    (adj_end,adj_cost),adj_time=timed(device,evaluate,field,cal,rows,center,a,chunk)
    adj,adj_fit=timed(device,fit_scores,adj_end,ref,single,pair,center,a,pool,True)
    adj_index=int(adj['adjacent'].argmin()); del unary_end,adj_end
    methods={
        'uniform_euler':method_spec('uniform_euler','euler',uniform,0,0.),
        'v3_center':method_spec('v3_center','euler',center,center_cost,center_sec,center_cal,center_info),
        'unary_even':method_spec('unary_even','euler',grid_for(center,a,pool[selected['unary_even']]),center_cost+unary_cost,center_sec+u_time),
        'unary_odd_even':method_spec('unary_odd_even','euler',grid_for(center,a,pool[selected['unary_odd_even']]),center_cost+unary_cost,center_sec+u_time),
        'linear':method_spec('linear','euler',grid_for(center,a,pool[selected['linear']]),center_cost+unary_cost,center_sec+u_time),
        'v3_rerank':method_spec('v3_rerank','euler',grid_for(center,a,pool[rerank_idx]),total_cost,center_sec+u_time+extra_time,measured[rerank_idx],
                                 {'unary_cost':unary_cost,'extra_cost':extra_cost,'shortlist_ids':proposals.tolist(),'new_ids':extra_ids.tolist()}),
        'adjacent':method_spec('adjacent','euler',grid_for(center,a,pool[adj_index]),center_cost+adj_cost,center_sec+adj_time+adj_fit),
        'best_single':method_spec('best_single','euler',grid_for(center,a,pool[int(ids[single_truth.argmin()])]),center_cost+unary_cost,center_sec+unary_time,float(single_truth.min())),
    }
    (greedy,greedy_info),gt=timed(device,greedy_search,field,cal,ref,pool,center,a,chunk,rerank_cost)
    methods['greedy_lattice']=method_spec('greedy_lattice','euler',grid_for(center,a,greedy),center_cost+greedy_info['nfe_per_sample'],center_sec+gt,greedy_info['cal_mean_rms'],greedy_info)
    rnd_ids=matched_random_subset(pool,rerank_cost,seed+9000+k)
    (out,rc),rt=timed(device,evaluate,field,cal,pool[rnd_ids],center,a,chunk)
    val=actual_scores(out,ref); best=int(rnd_ids[val.argmin()]);del out
    methods['random_lattice']=method_spec('random_lattice','euler',grid_for(center,a,pool[best]),center_cost+rc,center_sec+rt,float(val.min()),{'candidates':len(rnd_ids),'budget':rerank_cost})
    (best,detail),wall=timed(device,param_search,field,cal,ref,k,total_cost,chunk,'euler',None)
    # This family search is independent; it cannot get the v3-selected center for free.
    methods['strong_param_euler']=method_spec('strong_param_euler','euler',best['grid'],detail['nfe_per_sample'],wall,best['cal_mean_rms'],detail)
    methods['uniform_heun']=method_spec('uniform_heun','heun',np.linspace(0,1,k//2+1),0,0.)
    (best,detail),wall=timed(device,param_search,field,cal,ref,k,total_cost,chunk,'heun',None)
    methods['strong_param_heun']=method_spec('strong_param_heun','heun',best['grid'],detail['nfe_per_sample'],wall,best['cal_mean_rms'],detail)
    methods['uniform_midpoint']=method_spec('uniform_midpoint','midpoint',np.linspace(0,1,k//2+1),0,0.)
    assert all(m['nfe']==k for m in methods.values())
    return {'budget':k,'center':center_info,'center_profile_cost_included':True,'pool_size':len(pool),
            'unary_probe_seconds':unary_time,'unary_fit_seconds':fit_time,'adjacent_probe_seconds':adj_time,'adjacent_fit_seconds':adj_fit,
            'methods':methods}


def calibrate(field,device,cfg,seed,log):
    cal=noise(cfg['n_cal'],seed+120001,device); test=noise(cfg['n_paired'],seed+240001,device); chunk=cfg['chunk']
    with torch.inference_mode(): field(cal[:min(chunk,len(cal))],0.)
    path,ct=timed(device,reference_path,field,cal,cfg['fine_steps'],chunk,True)
    ref=path[-1]
    test_ref,tt=timed(device,reference_path,field,test,cfg['fine_steps'],chunk,False)
    nc=min(cfg['convergence_n'],len(test)); refined,rt=timed(device,reference_path,field,test[:nc],cfg['fine_steps']*2,chunk,False)
    refinfo={'steps':cfg['fine_steps'],'nfe_per_cal_sample':cfg['fine_steps']*4,'cal_seconds':ct,'test_seconds':tt,
             'convergence_n':nc,'convergence_seconds':rt,'fine_vs_double_mean_rms':score(refined,test_ref[:nc])}
    (prof,ts),pt=timed(device,local_profile,field,path,chunk); del path,refined
    result={'seed':seed,'reference':refinfo,'local_profile':{'values':prof.tolist(),'time':ts.tolist(),'seconds':pt,'nfe_per_sample':len(prof)},'cases':[]}
    errors={}; images={'rk4_reference':cpu(test_ref[:8])}
    for k in cfg['budgets']:
        log(f'Calibrating {k} NFE...')
        c=calibrate_budget(field,cal,ref,prof,ts,pt,k,cfg,seed); result['cases'].append(c)
        for name,m in c['methods'].items():
            grid=np.asarray(m['grid'])
            val,wall=timed(device,sample,field,test,grid,chunk,m['solver'])
            m['paired']=metrics(val,test_ref);m['paired_seconds']=wall
            errors[f'{k}_{name}']=rms(cpu(val-test_ref));images[f'{k}_{name}']=cpu(val[:8])
        log(f"  {k} NFE RMS uniform={c['methods']['uniform_euler']['paired']['mean_rms']:.5f}, strong_param={c['methods']['strong_param_euler']['paired']['mean_rms']:.5f}, v3={c['methods']['v3_rerank']['paired']['mean_rms']:.5f}, tuned Heun={c['methods']['strong_param_heun']['paired']['mean_rms']:.5f}")
    if cfg['high_nfe']:
        k=cfg['high_nfe']; grid=np.linspace(0,1,k//2+1)
        m=method_spec('high_heun','heun',grid,0,0.);v,t=timed(device,sample,field,test,grid,chunk,'heun')
        m['paired']=metrics(v,test_ref);m['paired_seconds']=t; errors[f'{k}_high_heun']=rms(cpu(v-test_ref));images[f'{k}_high_heun']=cpu(v[:8])
        result['high_reference']=m
    return result,errors,images
