"""Schedule perturbation lattice with reusable signed pair-interaction surrogate."""
import itertools

import numpy as np
import torch

from numerics import velocity


def lattice_grid(choice, amplitude=0.4):
    choice = np.asarray(choice, dtype=np.int64)
    nfe = len(choice)+1
    shift = np.asarray([0.,-amplitude,amplitude])[choice]
    return np.r_[0., (np.arange(1,nfe)+shift)/nfe, 1.]


def lattice_candidates(nfe, n_candidates=0, seed=0):
    m=nfe-1
    total=3**m
    if total>100000000:
        raise ValueError("Lattice is too large for integer codes")
    if n_candidates and n_candidates<total:
        rng=np.random.default_rng(seed)
        selection=np.sort(rng.choice(total-1, size=n_candidates-1, replace=False)+1)
        codes=np.r_[0,selection]
    else:
        codes=np.arange(total)
    return ((codes[:,None]//(3**np.arange(m)))%3).astype(np.int8)


@torch.inference_mode()
def evaluate_lattice(field,x0,choices,amplitude,chunk):
    """Exact Euler rollout on candidate grids; reuse all shared prefix derivatives."""
    choices=np.asarray(choices,dtype=np.int64)
    count,m=choices.shape;nfe=m+1;n,dim=x0.shape
    if m<1 or not 0<amplitude<.5 or np.any((choices<0)|(choices>2)):
        raise ValueError("Invalid lattice")
    powers=3**np.arange(m,dtype=np.int64)
    codes=choices@powers
    if len(np.unique(codes))!=count:
        raise ValueError("Duplicate lattice candidates")
    prefix=np.zeros(1,dtype=np.int64)
    states=x0[None,:,:]
    shifts=np.asarray([0.,-amplitude,amplitude])
    cost=0
    for i in range(nfe):
        digit=(prefix//powers[i-1])%3 if i else np.zeros(len(prefix),dtype=np.int64)
        times=(i+shifts[digit])/nfe if i else np.zeros(len(prefix))
        v=torch.empty_like(states)
        for d in np.unique(digit):
            ids=np.flatnonzero(digit==d)
            ti=torch.as_tensor(ids,device=x0.device)
            pts=states[ti].flatten(0,1)
            v[ti]=velocity(field,pts,float(times[ids[0]]),chunk).reshape(-1,n,dim)
        cost+=len(prefix)
        if i==m:
            h=torch.as_tensor(1-times,dtype=x0.dtype,device=x0.device)
            states=states+h[:,None,None]*v
            break
        nxt=np.unique(codes%(powers[i]*3))
        parent=np.searchsorted(prefix,nxt%powers[i])
        end=(i+1+shifts[(nxt//powers[i])%3])/nfe
        h=torch.as_tensor(end-times[parent],dtype=x0.dtype,device=x0.device)
        ix=torch.as_tensor(parent,device=x0.device)
        states=states[ix]+h[:,None,None]*v[ix]
        prefix=nxt
    order=torch.as_tensor(np.searchsorted(prefix,codes),device=x0.device)
    return states[order],cost


def probe_choices(nfe,max_distance=None):
    m=nfe-1
    pairs=[(i,j) for i,j in itertools.combinations(range(m),2)
           if max_distance is None or j-i<=max_distance]
    rows=[np.zeros(m,dtype=np.int8)]
    single=[]
    for i in range(m):
        for d in (1,2):
            row=rows[0].copy();row[i]=d;rows.append(row)
            single.append((i,d))
    double=[]
    for i,j in pairs:
        for a,b in itertools.product((1,2),repeat=2):
            row=rows[0].copy();row[i]=a;row[j]=b;rows.append(row)
            double.append((i,j,a,b))
    return np.stack(rows),np.asarray(single,dtype=np.int64).reshape(-1,2),np.asarray(double,dtype=np.int64).reshape(-1,4)


def prefix_cost(choices):
    """Per-noise sample field evaluations under exact shared-prefix reuse."""
    choices=np.asarray(choices,dtype=np.int64)
    m=choices.shape[1]
    codes=choices@(3**np.arange(m,dtype=np.int64))
    return sum(len(np.unique(codes%(3**i))) for i in range(m+1))


def candidate_pool(nfe,n_candidates,seed):
    random=lattice_candidates(nfe,n_candidates,seed)
    probes,_,_=probe_choices(nfe)
    return np.unique(np.concatenate((random,probes)),axis=0)


def matching_indices(pool,subset):
    lookup={tuple(row):i for i,row in enumerate(pool)}
    return np.asarray([lookup[tuple(row)] for row in subset],dtype=np.int64)


def matched_random_subset(choices,budget,seed):
    """Use a fixed random order, keeping as many candidates as the prefix cost permits."""
    zero=np.flatnonzero(np.all(choices==0,axis=1))
    if len(zero)!=1:
        raise ValueError("Expected exactly one uniform baseline")
    others=np.setdiff1d(np.arange(len(choices)),zero)
    order=np.r_[zero,np.random.default_rng(seed).permutation(others)]
    if prefix_cost(choices[order[:1]])>budget:
        raise ValueError("Offline budget is below one schedule")
    lo,hi=1,len(order)+1
    while hi-lo>1:
        mid=(hi+lo)//2
        if prefix_cost(choices[order[:mid]])<=budget:
            lo=mid
        else:
            hi=mid
    return order[:lo]


def matched_greedy_subset(choices,truth,budget):
    """Replay direct coordinate descent with the same unique-prefix budget.

    Access true scores only after candidates are added to the evaluated set.
    A fixed node/digit order determines a partially affordable neighborhood.
    """
    lookup={tuple(row):i for i,row in enumerate(choices)}
    current=lookup[tuple(np.zeros(choices.shape[1],dtype=int))]
    evaluated=[current]
    seen={current}
    while True:
        c=choices[current]
        added=False
        for j in range(len(c)):
            for digit in (0,1,2):
                if digit==c[j]:
                    continue
                other=c.copy();other[j]=digit
                idx=lookup.get(tuple(other))
                if idx is None or idx in seen:
                    continue
                if prefix_cost(choices[evaluated+[idx]])<=budget:
                    evaluated.append(idx);seen.add(idx);added=True
        next_best=min(evaluated,key=lambda i:truth[i])
        if not added or next_best==current:
            return np.asarray(evaluated,dtype=np.int64)
        current=next_best


def lattice_probes(field,x0,nfe,amplitude,chunk):
    choices,single,pair=probe_choices(nfe)
    end,cost=evaluate_lattice(field,x0,choices,amplitude,chunk)
    baseline=end[0]
    d=end[1:1+len(single)]-baseline
    p=end[1+len(single):]-baseline
    first_i=2*pair[:,0]+pair[:,2]-1
    first_j=2*pair[:,1]+pair[:,3]-1
    p=p-d[torch.as_tensor(first_i,device=x0.device)]-d[torch.as_tensor(first_j,device=x0.device)]
    return baseline,d,p,single,pair,cost


def lattice_predictions(choices,base_error,d,p,single,pair,chunk=64):
    """Compute first-/second-order surrogate scores in bounded CPU blocks."""
    base_error=np.asarray(base_error,dtype=np.float64)
    d=np.asarray(d,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    n,dim=base_error.shape
    dn=np.linalg.norm(d,axis=-1)
    bnorm=np.linalg.norm(base_error,axis=-1)
    output={name:[] for name in ("linear_l2","linear_mse","pair_l2","pair_mse",
                                  "half_l2","half_mse","capped_l2","capped_mse",
                                  "adjacent_l2","adjacent_mse")}
    adj=(pair[:,1]-pair[:,0])==1
    for i in range(0,len(choices),chunk):
        c=choices[i:i+chunk]
        s=(c[:,single[:,0]]==single[:,1]).astype(np.float64)
        pair_feat=((c[:,pair[:,0]]==pair[:,2]) & (c[:,pair[:,1]]==pair[:,3])).astype(np.float64)
        f=base_error[None]+(s@d.reshape(len(d),-1)).reshape(-1,n,dim)
        correction=(pair_feat@p.reshape(len(p),-1)).reshape(-1,n,dim)
        local=(pair_feat[:,adj]@p[adj].reshape(int(adj.sum()),-1)).reshape(-1,n,dim)
        scale=bnorm[None]+s@dn
        cap=np.minimum(1.,scale/np.maximum(np.linalg.norm(correction,axis=-1),1e-12))
        for name,z in [("linear",f),("pair",f+correction),("half",f+.5*correction),
                       ("capped",f+correction*cap[...,None]),("adjacent",f+local)]:
            mag=np.linalg.norm(z,axis=-1)
            output[name+"_l2"].append(mag.mean(1))
            output[name+"_mse"].append((mag**2).mean(1))
    return {k:np.concatenate(v) for k,v in output.items()}
