"""Nonuniform knot lattices, unary curvature estimates, and independent audits."""
import time
import numpy as np
import torch

from lattice import candidate_pool, prefix_cost, probe_choices, matched_random_subset, matched_greedy_subset
from numerics import velocity, euler_sample, spearman, build_grid, sliced_wasserstein


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def timed(device, fn, *args):
    sync(device)
    start = time.perf_counter()
    result = fn(*args)
    sync(device)
    return result, time.perf_counter() - start


def knot_times(center, amplitude):
    center = np.asarray(center, dtype=np.float64)
    h = np.diff(center)
    if center[0] != 0 or center[-1] != 1 or np.any(h <= 0) or not 0 < amplitude < .5:
        raise ValueError('Expected strictly increasing [0,1] center and 0 < amplitude < .5')
    eps = amplitude * np.minimum(h[:-1], h[1:])
    return np.stack([center[1:-1], center[1:-1]-eps, center[1:-1]+eps], 1), eps


def grid_for(center, amplitude, choice):
    times, _ = knot_times(center, amplitude)
    return np.r_[0., times[np.arange(len(choice)), choice], 1.]


@torch.inference_mode()
def evaluate(field, x0, choices, center, amplitude, chunk):
    """Exact batched Euler: each unique prefix's velocity is computed once."""
    choices = np.asarray(choices, dtype=np.int64)
    times, _ = knot_times(center, amplitude)
    m = len(center)-2
    if choices.ndim != 2 or choices.shape[1] != m or np.any((choices < 0) | (choices > 2)):
        raise ValueError('Bad choices')
    n, dim = x0.shape
    powers = 3**np.arange(m, dtype=np.int64)
    codes = choices @ powers
    if len(np.unique(codes)) != len(codes):
        raise ValueError('Duplicate choices')
    prefixes = np.array([0], dtype=np.int64)
    states = x0[None]
    cost = 0
    for i in range(m+1):
        digits = (prefixes // powers[i-1]) % 3 if i else np.zeros(1, dtype=np.int64)
        t = times[i-1, digits] if i else np.zeros(1)
        v = torch.empty_like(states)
        for d in np.unique(digits):
            ids = np.flatnonzero(digits == d)
            ix = torch.as_tensor(ids, device=x0.device)
            v[ix] = velocity(field, states[ix].flatten(0, 1), float(t[ids[0]]), chunk).reshape(-1, n, dim)
        cost += len(prefixes)
        if i == m:
            dt = torch.as_tensor(1-t, dtype=x0.dtype, device=x0.device)
            states = states + dt[:, None, None]*v
            break
        nxt = np.unique(codes % (powers[i]*3))
        parent = np.searchsorted(prefixes, nxt % powers[i])
        end = times[i, (nxt // powers[i]) % 3]
        dt = torch.as_tensor(end-t[parent], dtype=x0.dtype, device=x0.device)
        ix = torch.as_tensor(parent, device=x0.device)
        states = states[ix]+dt[:, None, None]*v[ix]
        prefixes = nxt
    if cost != prefix_cost(choices):
        raise AssertionError('Prefix cost mismatch')
    return states[torch.as_tensor(np.searchsorted(prefixes, codes), device=x0.device)], cost


def cpu(x):
    return x.detach().cpu().numpy()


def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=-1))


def actual_scores(endpoints, ref):
    return rms(cpu(endpoints)-cpu(ref)[None]).mean(1)


def unary_basis(base, d, center, amplitude):
    """Return two no-extra-evaluation approximations of adjacent second differences."""
    h = np.diff(center)
    _, eps = knot_times(center, amplitude)
    e = eps[:, None, None]
    d = np.asarray(d, dtype=np.float64).reshape(len(eps), 2, *base.shape)
    # d[:,0] = negative shift; d[:,1] = positive shift.
    q = (d[:, 0]+d[:, 1])/(2*e**2)
    r = (d[:, 1]-d[:, 0])/(4*e)
    even = (q[:-1]+q[1:])/4
    left = (h[:-2,None,None]*q[:-1]-r[:-1])/(h[:-2]+h[1:-1])[:,None,None]
    right = (r[1:]+h[2:,None,None]*q[1:])/(h[1:-1]+h[2:])[:,None,None]
    odd_even = (left+right)/2
    scale = (-2*eps[:-1]*eps[1:])[:,None,None]
    return even*scale, odd_even*scale


def features(choices, singles, mode, pairs=None):
    c = np.asarray(choices)
    col = [np.ones((len(c), 1)), (c[:, singles[:,0]] == singles[:,1]).astype(np.float64)]
    if mode in ('unary_even', 'unary_odd_even'):
        signed = np.array([0.,-1.,1.])[c]
        col.append(signed[:,:-1]*signed[:,1:])
    elif mode == 'adjacent':
        col.append(((c[:,pairs[:,0]] == pairs[:,2]) & (c[:,pairs[:,1]] == pairs[:,3])).astype(np.float64))
    return np.concatenate(col, axis=1)


def gram_scores(basis, weights, block=256):
    """Exact mean per-sample RMS of the vector surrogate; no candidate x pixel tensor."""
    b = np.asarray(basis, dtype=np.float64).transpose(1,0,2)
    gram = (b @ b.transpose(0,2,1))/b.shape[-1]
    output = []
    for i in range(0, len(weights), block):
        w = weights[i:i+block]
        squared = np.sum((w[None] @ gram)*w[None], axis=-1)
        output.append(np.sqrt(np.maximum(squared, 0.)).mean(0))
    return np.concatenate(output)


def fit_scores(end, ref, singles, pairs, center, amplitude, pool, adjacent=False):
    end = cpu(end).astype(np.float64)
    base = end[0]-cpu(ref)
    d = end[1:1+len(singles)]-end[0]
    b = np.concatenate((base[None], d))
    if adjacent:
        cross = end[1+len(singles):]-end[0]-d[2*pairs[:,0]+pairs[:,2]-1]-d[2*pairs[:,1]+pairs[:,3]-1]
        return {'adjacent': gram_scores(np.concatenate((b,cross)), features(pool, singles, 'adjacent', pairs))}
    even, both = unary_basis(base, d, center, amplitude)
    return {'linear': gram_scores(b, features(pool, singles, 'linear')),
            'unary_even': gram_scores(np.concatenate((b,even)), features(pool,singles,'unary_even')),
            'unary_odd_even': gram_scores(np.concatenate((b,both)), features(pool,singles,'unary_odd_even'))}


@torch.inference_mode()
def local_profile(field, path, chunk):
    steps = len(path)-1
    k = min(16, steps)
    if steps % k:
        k = steps
    stride = steps//k
    p = []
    for i in range(k):
        a = path[i*stride]
        z = a + velocity(field,a,i/k,chunk)/k
        p.append(float(rms(cpu(z-path[(i+1)*stride])).mean()))
    return np.asarray(p), (np.arange(k)+.5)/k


@torch.inference_mode()
def select_center(field, cal, ref, profile, times, nfe, chunk, terminal=None):
    """Small fixed family; choose using calibration only, before lattice probes."""
    u = np.linspace(0,1,nfe+1)
    grids = {'power_0.65':u**.65, 'power_0.8':u**.8, 'power_1.25':u**1.25,
             'power_1.5':u**1.5, 'local':build_grid(profile,times,nfe)}
    if terminal is not None:
        grids['terminal']=build_grid(terminal[0],terminal[1],nfe)
    costs = {}; vals = {}
    for name, g in grids.items():
        vals[name] = float(rms(cpu(euler_sample(field,cal,g,chunk)-ref)).mean())
        costs[name] = g.tolist()
    best = min(vals, key=vals.get)
    return grids[best], {'selected':best, 'scores':vals, 'grids':costs, 'nfe_per_sample':len(grids)*nfe}


def metrics(out, ref, target=None, projections=None):
    x, r = cpu(out), cpu(ref)
    err = rms(x-r)
    ans = {'mean_rms':float(err.mean()), 'median_rms':float(np.median(err)),
           'p90_rms':float(np.quantile(err,.9)), 'rmse':float(np.sqrt(np.mean(err**2)))}
    if target is not None:
        ans['swd_target']=sliced_wasserstein(x,target,projections)
        ans['swd_reference']=sliced_wasserstein(x,r,projections)
    else:
        # Clipped pixel domain [-1,1] mapped to [0,1], using fixed range.
        delta=(np.clip(x,-1,1)-np.clip(r,-1,1))/2
        mse=np.mean(delta.astype(np.float64)**2,axis=1)
        ans['clipped_psnr_mean_db']=float((-10*np.log10(np.maximum(mse,1e-15))).mean())
    return ans


def index_map(pool, choices):
    lookup={tuple(c):i for i,c in enumerate(pool)}
    return np.asarray([lookup[tuple(c)] for c in choices],dtype=np.int64)


def rank_stats(pred, truth, ids):
    pred=pred[ids]
    rho=spearman(pred,truth) if len(ids)>1 else float('nan')
    ix=int(np.argmin(pred))
    return {'spearman':float(rho) if np.isfinite(rho) else None,
            'audit_best_selected_regret_pct':float(100*(truth[ix]/max(float(np.min(truth)),1e-15)-1)),
            'audit_best_selected_rank':int(np.sum(truth<truth[ix])+1)}


def run_case(field, cal, test, cal_ref, test_ref, center, amplitude, nfe, cfg, seed, target=None, projections=None):
    device=cal.device
    chunk=cfg['chunk']
    pool=candidate_pool(nfe,cfg['candidate_cap'],seed)
    adj_rows,singles,pairs=probe_choices(nfe,max_distance=1)
    one=adj_rows[:1+len(singles)]
    (unary_end, unary_cost), t1=timed(device,evaluate,field,cal,one,center,amplitude,chunk)
    preds, g1=timed(device,fit_scores,unary_end,cal_ref,singles,pairs,center,amplitude,pool,False)
    (pair_end,pair_cost), t2=timed(device,evaluate,field,cal,adj_rows,center,amplitude,chunk)
    extra,g2=timed(device,fit_scores,pair_end,cal_ref,singles,pairs,center,amplitude,pool,True)
    preds.update(extra)
    selected={k:int(v.argmin()) for k,v in preds.items()}
    selected['center']=int(index_map(pool,one[:1])[0])
    single_truth=actual_scores(unary_end,cal_ref)
    one_ids=index_map(pool,one)
    selected['best_single']=int(one_ids[single_truth.argmin()])
    selected['best_adjacent_probe']=int(index_map(pool,adj_rows)[actual_scores(pair_end,cal_ref).argmin()])
    # Optional small confirmatory shortlist: use both analytic variants, and
    # retain the best observed single probe as an incumbent. No pair probes.
    # Count the extra rollouts separately; do not assume cross-stage prefix reuse.
    rerank=None
    if cfg['rerank_top']:
        proposals=np.unique(np.concatenate([np.argsort(preds[k],kind='stable')[:cfg['rerank_top']]
                                             for k in ('unary_even','unary_odd_even')]))
        extra_ids=np.setdiff1d(proposals,one_ids)
        measured={int(i):float(v) for i,v in zip(one_ids,single_truth)}
        extra_cost=0; extra_wall=0.
        if len(extra_ids):
            (extra_end,extra_cost),extra_wall=timed(device,evaluate,field,cal,pool[extra_ids],center,amplitude,chunk)
            measured.update({int(i):float(v) for i,v in zip(extra_ids,actual_scores(extra_end,cal_ref))})
            del extra_end
        selected['unary_rerank']=min(measured,key=measured.get)
        rerank={'shortlist_ids':proposals.tolist(),'new_candidate_ids':extra_ids.tolist(),'extra_nfe_per_sample':extra_cost,
                'nfe_per_sample':unary_cost+extra_cost,'extra_seconds':extra_wall,'selected_cal_mean_rms':measured[selected['unary_rerank']]}
    # Direct random competes at each offline budget. Candidate list is fixed before outcomes.
    random_details={}
    budgets=[('random_unary_budget',unary_cost),('random_adjacent_budget',pair_cost)]
    if rerank is not None: budgets.append(('random_rerank_budget',rerank['nfe_per_sample']))
    for label,budget in budgets:
        ids=matched_random_subset(pool,budget,seed+991)
        (rnd_end,cost),wall=timed(device,evaluate,field,cal,pool[ids],center,amplitude,chunk)
        val=actual_scores(rnd_end,cal_ref)
        selected[label]=int(ids[val.argmin()])
        random_details[label]={'nfe_per_sample':cost,'candidates':len(ids),'seconds':wall,
                               'selected_cal_mean_rms':float(val.min())}
        del rnd_end
    # Independent audit: at least three changed knots, never used in selecting schedules.
    rng=np.random.default_rng(seed+177)
    unseen=np.flatnonzero((pool!=0).sum(1)>=3)
    cnt=min(len(unseen),cfg['audit_candidates']) if cfg['audit_candidates'] else len(unseen)
    ids=np.sort(rng.choice(unseen,cnt,replace=False)) if cnt else unseen
    a_n=min(cfg['audit_test_n'],len(test))
    if len(ids):
        (outs,ac),at=timed(device,evaluate,field,cal,pool[ids],center,amplitude,chunk)
        truth=actual_scores(outs,cal_ref); del outs
        (outs,tc),tt=timed(device,evaluate,field,test[:a_n],pool[ids],center,amplitude,chunk)
        fresh=actual_scores(outs,test_ref[:a_n]); del outs
        audit={k:{'calibration':rank_stats(v,truth,ids),'heldout':rank_stats(v,fresh,ids)} for k,v in preds.items()}
        audit_details={'candidates':len(ids),'test_n':a_n,'cal_nfe_per_sample':ac,'test_nfe_per_sample':tc,
                       'seconds':at+tt,'choice_ids':ids.tolist(),'pred':{k:v[ids].tolist() for k,v in preds.items()},
                       'cal_truth':truth.tolist(),'test_truth':fresh.tolist(),'rank':audit}
    else:
        audit_details={'candidates':0,'rank':{}}
    oracle_details=None
    if cfg['oracle']:
        (ends,oc),ow=timed(device,evaluate,field,cal,pool,center,amplitude,chunk)
        val=actual_scores(ends,cal_ref); del ends
        selected['cal_pool_oracle']=int(val.argmin())
        greedy={}
        for random_label,budget in budgets:
            label=random_label.replace('random_','greedy_')
            gi=matched_greedy_subset(pool,val,budget)
            selected[label]=int(gi[val[gi].argmin()])
            greedy[label]={'nfe_per_sample':prefix_cost(pool[gi]),'candidates':len(gi)}
        oracle_details={'nfe_per_sample':oc,'seconds':ow,'regret_pct':{k:float(100*(val[i]/max(float(val.min()),1e-15)-1)) for k,i in selected.items()},'cal_truth':val.tolist()}
        oracle_details['greedy_replay']=greedy
    results={}; images={}
    # Evaluate each selected schedule on the same full independent noise panel.
    for name,i in selected.items():
        grid=grid_for(center,amplitude,pool[i])
        out,wall=timed(device,euler_sample,field,test,grid,chunk)
        results[name]={'choice':pool[i].tolist(),'grid':grid.tolist(),'candidate_id':i,'nfe':nfe,'seconds':wall,
                       'metrics':metrics(out,test_ref,target,projections)}
        if target is None:
            images[name]=cpu(out[:8])
    # Gram timing includes host transfer, fitting and ranking; no shared reference/center costs.
    return {'center_grid':np.asarray(center).tolist(),'amplitude':amplitude,'nfe':nfe,'pool_size':len(pool),
            'offline':{'unary':{'nfe_per_sample':unary_cost,'probe_seconds':t1,'fit_seconds':g1,'probes':len(one)},
                       'adjacent':{'nfe_per_sample':pair_cost,'probe_seconds':t2,'fit_seconds':g2,'probes':len(adj_rows)},
                       'rerank':rerank,'random':random_details},'audit':audit_details,'oracle':oracle_details,'methods':results}, images
