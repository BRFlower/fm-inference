"""v8.8 Fixed solver allocation and independent counterfactual tests."""
import argparse, json, time, zipfile
from pathlib import Path
import numpy as np
import torch
from followup import freeze, atomic_json, read_json, log, rig, load_baseline
from quality import sha
from study import sync
from reporting import write_csv
from midpoint_context_mixture import ROUTE_SEEDS, inputs
from midpoint_router import ROUTES, finish_route, context_signals, fid_and_covariance_gradient
from midpoint_adaptive import vec_velocity as vel
from midpoint_crossbudget import noise_panel, assign
from midpoint_hybrid_mixture import grouped_sample
from midpoint_frontier import sample_policy

C5=[.825,.65,.725,.775,.8,.85,.875,.925,1.]
L=len(C5)
B=[5.2,5.25,5.4,5.5]
SEEDS=[204101,204102,204103]
def quota(b,n,start=0,total=None):
    if total is not None and start+n<=total:
        def cum(i):
            return round((b-5)*i) if i==total else round((b-5)*i/C)*C
        if total%W==0 or total%W>=C*3:
            return cum(start+n)-cum(start)
    return round((b-5)*(start+n))-round((b-5)*start)

def signals(x,v,t,prev):
    def rms(y): return y.square().mean(1).sqrt()
    y=x+(1-t)*v
    a,b=rms(x),rms(v)
    base=torch.stack([a,b,rms(y),rms(v-prev),rms(y-x),
          (v*x).mean(1)/(a*b).clamp_min(1e-7),(y.abs()>1).float().mean(1),
          x.mean(1),v.mean(1),y.mean(1)],1)
    return context_signals(x,v,t,base)

def advance(x,k,m,arm):
    h=H if arm==5 else T
    d=H/2 if m==2 or arm==5 else T/2
    j=vel(F,x+d*k,d,C)
    if arm==5:
        r=vel(F,x+.75*h*j,.75*h,C)
        y=x+h*((2/9)*k+(1/3)*j+(4/9)*r)
    else:
        y=x+h*(j if m==1 else k+(j-k)*(h/(2*d)))
    v=vel(F,y,h,C)
    return y,v,signals(y,v,h,j)

def finish(y,v,arm,idx):
    if arm==6: return finish_route(F,y,v,T,R[idx],C)
    a=A[idx].reshape(-1,1).expand(len(y),1)
    h=1-H
    j=vel(F,y+h*a*v,(H+h*a).flatten(),C)
    return y+h*(v+(j-v)/(2*a))

def embed(y):
    if not torch.isfinite(y).all(): raise ValueError('nonfinite image')
    pixels=(y.reshape(-1,3,32,32)*127.5+128).clamp(0,255).to(torch.uint8)
    return feature(pixels).float().cpu().numpy()

def fit(x,y,reg):
    x=x.astype(float)
    mu=x.mean(0)
    sd=np.maximum(x.std(0),1e-5)
    z=np.clip((x-mu)/sd,-4,4)
    u=z-z.mean(0)
    w=np.linalg.solve(u.T@u+np.eye(z.shape[1])*reg*len(z),u.T@(y-y.mean(0)))
    return [a.astype('float32').tolist() for a in (mu,sd,w,y.mean(0)-z.mean(0)@w)]

def predict(z,model):
    a,b,w,c=model
    if torch.is_tensor(z): return ((z-a)/b).clamp(-4,4)@w+c
    a,b,w,c=map(lambda t:np.asarray(t,np.float32),model)
    return np.clip((z-a)/b,-4,4)@w+c

def audit(pol):
    global F
    old=F
    calls=[]
    def counted(x,t):
        calls.append(len(x))
        return old(x,t)
    F=counted
    rows=[]
    try:
        n=W+13
        x=noise_panel(n,batch,723).to(D)
        for p in pol:
            calls.clear()
            y=sample(x,prepare(p),labels(p,n,1))
            if sum(calls)!=5*n+quota(p['budget'],n) or not torch.isfinite(y).all():
                raise ValueError('failed NFE check '+p['name'])
            rows.append(dict(name=p['name'],evaluations=sum(calls),samples=n,launches=len(calls)))
        a=x[:C]
        k=vel(F,a,0.,C)
        for arm,idx in [(5,0),(6,9)]:
            u,v,_=advance(a,k,1,arm)
            got=finish(u,v,arm,idx)
            if arm==5 and smoke: continue
            ref=methods[0] if arm==5 else dict(kind='fixed',nfe=6,t1=T,route=9)
            torch.testing.assert_close(got,sample_policy(F,a,ref,C),rtol=1e-4,atol=2e-5)
    finally: F=old
    write_csv(out/'audit.csv',rows)

def evaluate(names,n,seed):
    rows=[]
    noise=noise_panel(n,batch,seed).to(D)
    for name in names:
        path=out/f'eval_{seed}_{name}.json'
        if not path.exists():
            log(f'{seed}: {name} x {n}')
            p=prepare(by[name]); l=labels(p,n,seed+500)
            actual=5+quota(p['budget'],n)/n if 'mode' in p else float(np.mean([methods[i]['nfe'] for i in l]))
            sync(D); start=time.perf_counter()
            y=sample(noise,p,l)
            sync(D); ms=(time.perf_counter()-start)*1000/n
            log(f'{name} generated in {ms*n/1000:.1f}s ({1000/ms:.1f} images/s), extracting features')
            emb=np.concatenate([embed(a) for a in y.split(batch)])
            del y
            row=dict(name=name,seed=seed,n=n,budget=p['budget'],actual_nfe=actual,
                     fid=score_single(emb),ms_image=ms)
            atomic_json(path,row)
            log(f'{name} FID {row["fid"]:.5f}, {ms:.4f} ms/image')
        rows.append(read_json(path))
        write_csv(out/f'metrics_{seed}.csv',rows)
    return {r['name']:r for r in rows}

def score_single(e): return float(metric(e))

def pair(a,b,n,blocks):
    path=out/f'time_{a}_{b}_{n}.json'
    if path.exists(): return read_json(path)
    policies=[prepare(by[t]) for t in (a,b)]
    rows=[]
    for i in range(blocks+1):
        seed=204200+i+n
        x=noise_panel(n,batch,seed).to(D)
        t=[0.,0.]
        for j in ([1,0] if i%2 else [0,1]):
            p=policies[j]
            l=labels(p,n,seed+500)
            sync(D); start=time.perf_counter()
            y=sample(x,p,l)
            sync(D); t[j]=(time.perf_counter()-start)*1000/n
            if not torch.isfinite(y).all(): raise ValueError('timing output')
            del y
        if i: rows.append(dict(block=i,left=t[0],right=t[1],saved_pct=100*(1-t[0]/t[1])))
    g=np.array([r['saved_pct'] for r in rows])
    def actual(p):
        if 'mode' in p: return 5+quota(p['budget'],n)/n
        return float(np.mean([methods[i]['nfe'] for i in assign(p['weights'],n,0)]))
    summary=dict(candidate=a,reference=b,n=n,blocks=blocks,left_nfe=actual(policies[0]),
                 right_nfe=actual(policies[1]),median_pct=float(np.median(g)),
                 q25=float(np.quantile(g,.25)),q75=float(np.quantile(g,.75)),wins=int(sum(g>0)))
    log(f'{n} {a} vs {b} median reduction {np.median(g):.3f}%')
    result=dict(summary=summary,raw=rows)
    atomic_json(path,result)
    return result

def pack():
    tmp=out/'results.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.suffix in ('.json','.csv') and not f.name.startswith('fit_'): z.write(f,f.relative_to(out))
    tmp.replace(out/'fm-adaptive-v8.8-results.zip')

def status(stage):
    atomic_json(out/'status.json',dict(stage=stage,smoke=smoke,peak_allocated_mib=
                torch.cuda.max_memory_allocated(D)/2**20 if D.type=='cuda' else None))
    if stage=='complete_full': pack()
    log(stage)


def setup():
    global args,smoke,D,cfg,protocol,checkpoint,methods,router,H,T,R,A,C,N,W,batch,F,feature,metric,out,by
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['run','smoke','check'])
    parser.add_argument('--device')
    parser.add_argument('--cache87',type=Path,default=Path('fm-adaptive-v8.7'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--no-reuse',action='store_true')
    parser.add_argument('--no-download',action='store_true')
    for arg,v in [('baseline','fm-v4-pilot/fm-v4-results.zip'),
                  ('context','fm-midpoint-context-mixture/fm-midpoint-context-mixture-results.zip'),
                  ('route-cache','fm-midpoint-router'),('checkpoint-dir','fm-checkpoints'),
                  ('fid-cache','fm-checkpoints/fid'),('cifar-root','fm-checkpoints/cifar10')]:
        parser.add_argument('--'+arg,type=Path,default=Path(v))
    args=parser.parse_args()
    smoke=args.stage=='smoke'
    out=args.out or Path('fm-adaptive-v8.8'+('-smoke' if smoke else ''))
    D=torch.device(args.device or ('cpu' if smoke else 'cuda'))
    N,W=(80,32) if smoke else (4096,512)
    H=.46310000000000007
    if smoke:
        cfg,protocol,checkpoint,methods,router,*_=inputs(args,True)
        methods.append(dict(kind='fixed',name='fixed_route_9',nfe=6,t1=.366,route=9))
        by={}
        sources={}
    else:
        for attr in ['baseline','context']:
            p=getattr(args,attr)
            if not p.exists() and Path(p.name).exists(): setattr(args,attr,Path(p.name))
        cfg,protocol,checkpoint,*_=load_baseline(args.baseline)
        with zipfile.ZipFile(args.context) as z:
            previous=json.loads(z.read('config.json'))
            pol=json.loads(z.read('policies.json'))
            done=json.loads(z.read('status.json'))
        if (done['stage']!='complete_full' or done['smoke'] or previous['version']!='midpoint-context-mixture-v8.6'
            or previous['sources']['v4_sha256']!=sha(args.baseline) or previous['checkpoint']!=checkpoint
            or previous['fid_protocol']!=protocol): raise ValueError('v4/v8.6 inputs incompatible')
        sources=dict(context=sha(args.context),v4=sha(args.baseline))
        methods=pol['methods']
        router=next(x for x in methods if x['name']=='trajectory_router_6')
        wanted=['mix_5.2','fixed_mix_5.3','mix_5.4','fixed_mix_5.4','fixed_mix_5.45','fixed_mix_5.475',
                'mix_5.5','pair_fixed_route_9','context_5.2','context_5.4','context_5.5']
        archived={p['name']:p for p in pol['policies']}
        by={k:archived[k] for k in wanted}
        by['interp_5.25']=dict(name='interp_5.25',budget=5.25,weights=np.mean(
            [by[k]['weights'] for k in ('mix_5.2','fixed_mix_5.3')],axis=0).tolist())
        assert methods[0]['orders']==[3,2] and abs(methods[0]['grid'][1]-H)<1e-10 and methods[0]['coefficients'][1]==C5[0]
    T=router['t1']; C=cfg['chunk']; batch=cfg['fid_batch']
    for b in B+[5.3,5.45,5.475]:
        w=np.zeros(len(methods)); w[0]=6-b
        w[next(i for i,p in enumerate(methods) if p['name']=='fixed_route_9')]=b-5
        name=f'pair_{b}'
        by[name]=dict(name=name,budget=b,weights=w.tolist())
    if smoke: by['context_5.5']=dict(by['pair_5.5'],name='context_5.5')
    if not smoke: del by['pair_5.5']
    for p in by.values():
        assert abs(np.dot(p['weights'],[x['nfe'] for x in methods])-p['budget'])<1e-5
    log(f'inputs OK: {len(by)} references, chunk={C}, batch={batch}, T={T}')
    if args.stage=='check': return
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    freeze(out/'config.json',dict(version='8.8',sources=sources,n=N,window=W,seeds=SEEDS,train_select=list(PANELS),
        smoke=smoke,gpu=torch.cuda.get_device_name(D) if D.type=='cuda' else 'cpu',torch=str(torch.__version__),
        chunk=C,batch=batch,low=C5,high=ROUTES,grid=B,protocol=protocol,checkpoint=checkpoint))
    A=torch.tensor(C5,device=D); R=torch.tensor(ROUTES,device=D)
    F,feature,metric=rig(cfg,protocol,checkpoint,args,D)
    if smoke:
        raw=F
        F=lambda x,t:raw(x,t.reshape(-1,1) if torch.is_tensor(t) else t)




from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

PANELS=[*ROUTE_SEEDS,204081,204082]
RATES=[0.,.05,.1,.2,1.]
def panel(i):
    seed=PANELS[i]
    path=out/f'panel_{seed}.npz'
    if path.exists():
        with np.load(path) as archive: return dict(archive)
    cached={}
    if i<2 and not args.no_reuse and not smoke:
        name=['train_panel','select_panel'][i]
        try:
            old=read_json(args.cache87/'config.json')
            now=read_json(out/'config.json')
            if old['version']!='8.7' or old['train_select'][i]!=seed or any(old[k]!=now[k] for k in
              ['n','chunk','batch','protocol','checkpoint','low','high','sources','smoke']): raise ValueError('config')
            with np.load(args.cache87/name/'extra.npz') as a:
                cached['lo']=a['flo'][:,0].copy()
                cached['hi2']=a['fhi2'][:,9].copy()
            for d in [args.cache87/name/'routes',args.route_cache/name]:
                if (d/'panel.npz').exists() and read_json(d/'meta.json')['seed']==seed:
                    with np.load(d/'panel.npz') as a: cached['hi1']=a['features'][9].copy()
                    break
        except (OSError,KeyError,ValueError,zipfile.BadZipFile) as e:
            log(f'optional v8.7 cache {seed}: {e}; recomputing missing entries')
    noise=noise_panel(N,batch,seed)
    parts={}
    for j,u in enumerate(noise.split(batch)):
        x=u.to(D); k=vel(F,x,0.,C)
        s=x+H/2*k
        row={'g1':signals(x,k,0.,x).cpu().numpy(),'g2':signals(s,vel(F,s,H/2,C),H/2,k).cpu().numpy()}
        for key,arm,m in [('lo',5,1),('hi1',6,1),('hi2',6,2)]:
            if j==0 or key not in cached:
                y,v,_=advance(x,k,m,arm)
                fresh=embed(finish(y,v,arm,0 if arm==5 else 9))
                if key in cached and (cached[key].shape!=(N,fresh.shape[1]) or
                    not np.isfinite(cached[key]).all() or np.abs(cached[key][:len(x)]-fresh).mean()>1e-4):
                    del cached[key]
            row[key]=cached[key][j*batch:j*batch+len(x)] if key in cached else fresh
        for key,y in row.items(): parts.setdefault(key,[]).append(y)
        if j%32==0: log(f'panel {seed}: {j*batch}/{N} reused={list(cached)}')
    data={k:np.concatenate(v) for k,v in parts.items()}
    if not all(np.isfinite(a).all() for a in data.values()): raise ValueError('panel')
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez(f,**data)
    tmp.replace(path)
    atomic_json(out/f'source_{seed}.json',dict(seed=seed,reused=list(cached)))
    return data

def mix(d,mask):
    return np.where(mask[:,None],d['hi'],d['lo'])

def gradient(y):
    mu=y.mean(0,dtype=np.float64)
    _,g,_=fid_and_covariance_gradient(metric,torch.from_numpy(mu),torch.from_numpy(np.cov(y,rowvar=False)))
    return mu,g,len(y)

def marginal(d,grad):
    mu,g,n=grad
    # Difference of sample replacement costs for the two frozen solvers.
    a=torch.as_tensor(d['lo'],device=D,dtype=torch.float64)
    b=torch.as_tensor(d['hi'],device=D,dtype=torch.float64)
    center=torch.as_tensor(mu,device=D)
    direction=2*(center-torch.as_tensor(metric.mu,device=D))+(a+b-2*center)@torch.as_tensor(g,device=D)*(n/(n-1))
    return ((a-b)*direction).sum(1).cpu().numpy()

def random_order(n,seed):
    rng=np.random.default_rng(seed)
    return [rng.permutation(min(W,n-i)).astype(np.int64) for i in range(0,n,W)]

def allocate(z,b,rate,orders):
    # Rank a random subset with exactly its original number of expensive slots.
    # Empty subset is exactly the precommitted random assignment.
    dev=torch.is_tensor(z)
    n=len(z)
    mask=torch.zeros(n,dtype=torch.bool,device=z.device) if dev else np.zeros(n,bool)
    for j,o in enumerate(orders):
        a=j*W
        k=quota(b,len(o),a,n)
        hi,lo=round(rate*k),round(rate*(len(o)-k))
        mask[a+o[hi:k]]=True
        if hi:
            sub=torch.cat((o[:hi],o[k:k+lo])) if dev else np.concatenate((o[:hi],o[k:k+lo]))
            ids=a+sub
            # break ties independently of the original high/low split
            ids=ids.sort().values if dev else np.sort(ids)
            rank=torch.argsort(z[ids],descending=True,stable=True) if dev else np.argsort(-z[ids],kind='stable')
            mask[ids[rank[:hi]]]=True
    return mask

def rankfit(x,y):
    mu,sd,_,_=fit(x,y[:,None],1.)
    z=np.clip((x.astype(float)-mu)/sd,-4,4)
    rng=np.random.default_rng(888)
    i,j=rng.integers(len(x),size=(2,3*len(x)))
    diff=(z[i]-z[j])*np.sign(y[i]-y[j])[:,None]
    def fun(w):
        v=diff@w
        return np.logaddexp(0,-v).mean()+.125*(w@w),.25*w-(diff.T@expit(-v))/len(v)
    result=minimize(fun,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':60})
    if not np.isfinite(result.fun): raise ValueError('rank loss')
    return [mu,sd,result.x[:,None].tolist(),[0.]]

def model_set(x,y,b):
    labels=np.concatenate([allocate(v,b,1.,random_order(N,41)) for v in np.split(y,2)]).astype(float)
    return {'ridge':fit(x,y[:,None],.5),'imitate':fit(x,labels[:,None],.5),
            'pairrank':rankfit(x,y),'rankridge':fit(x,(rankdata(y)/len(y))[:,None],1.)}

def run_cell(data,b,m):
    path=out/f'cell_{m}_{b}.json'
    if path.exists(): return read_json(path)
    log(f'calibration: shared={m}, budget={b}')
    t,u,v,h=[dict(x=d['g'+str(m)],lo=d['lo'],hi=d['hi'+str(m)]) for d in data]
    def random_mask(seed): return allocate(np.zeros(N),b,0.,random_order(N,seed))
    bases=[mix(d,random_mask(901+i)) for i,d in enumerate([t,u])]
    # Only the opposite training fold contributes to each row's gradient.
    grad0=gradient(bases[0])
    y=np.concatenate([marginal(t,gradient(bases[1])),marginal(u,grad0)])
    x=np.concatenate([t['x'],u['x']])
    models=model_set(x,y,b)
    independent=gradient(np.concatenate(bases))
    order=random_order(N,903)
    baseline=float(metric(mix(v,random_mask(903))))
    records=[]
    for kind,model in models.items():
        z=predict(v['x'],model).ravel()
        for rate in RATES[1:]:
            a=allocate(z,b,rate,order)
            assert a.sum()==quota(b,N)
            fid=float(metric(mix(v,a)))
            records.append(dict(m=m,b=b,kind=kind,rate=rate,fid=fid,random=baseline,gain=baseline-fid))
    best=min(records,key=lambda r:r['fid'])
    p=dict(name=f'gate{m}_{b}',budget=b,m=m,mode='gate',gate=models[best['kind']],rate=best['rate'],kind=best['kind'])
    # No tuning or candidate selection on h. Both oracle variants see its future images.
    hm=random_mask(904); base=mix(h,hm); basefid=float(metric(base))
    same=marginal(h,gradient(base))
    equal=marginal(h,grad0)
    held=marginal(h,independent)
    pred=predict(h['x'],p['gate']).ravel()
    diag=[]
    for kind,z,rate in [('self_oracle',same,1.),('external_equal_n',equal,1.),
                        ('external_oracle',held,1.),('learned',pred,p['rate']),
                        ('learned_full',pred,1.),('shuffle',np.roll(pred,1),p['rate'])]:
        mask=allocate(z,b,rate,random_order(N,904))
        fid=float(metric(mix(h,mask)))
        rho=float(np.corrcoef(rankdata(z),rankdata(held))[0,1]) if np.ptp(z)*np.ptp(held)>0 else 0.
        diag.append(dict(prefix=m,budget=b,kind=kind,rate=rate,random=basefid,fid=fid,gain=basefid-fid,
                         rank_corr_external=rho,changed=int((mask!=hm).sum())))
    record=dict(policy=p,validation=records,diagnostic=diag,best_gain=best['gain'])
    atomic_json(path,record)
    return record

def prepare(p):
    if 'mode' not in p: return p
    return dict(p,gate=[torch.tensor(a,device=D,dtype=torch.float32) for a in p['gate']])

def labels(p,n,seed):
    if 'mode' not in p: return assign(p['weights'],n,seed)
    return [torch.as_tensor(t,device=D) for t in random_order(n,seed)]

def window(x,p,order,n,offset,trace):
    m=p['m']; k=vel(F,x,0.,C)
    if m==2:
        s=x+H/2*k
        j=vel(F,s,H/2,C)
    mode=p['mode']
    count=quota(p['budget'],len(x),offset,n)
    if mode=='random': chosen=order
    else:
        obs=signals(x,k,0.,x) if m==1 else signals(s,j,H/2,k)
        z=predict(obs,p['gate']).flatten()
        if mode=='shuffle': z=z.roll(1)
        hi,lo=round(p['rate']*count),round(p['rate']*(len(x)-count))
        sub=torch.cat((order[:hi],order[count:count+lo])).sort().values
        ranked=sub[torch.argsort(z[sub],descending=True,stable=True)]
        chosen=torch.cat((order[hi:count],ranked,order[count+lo:]))
    if trace is not None: trace.append(chosen[:count].cpu().numpy()+offset)
    y=torch.empty_like(x)
    for arm,ids in [(5,chosen[count:]),(6,chosen[:count])]:
        if not len(ids): continue
        h=H if arm==5 else T
        u,a=x.index_select(0,ids),k.index_select(0,ids)
        second=j.index_select(0,ids) if m==2 else vel(F,u+h/2*a,h/2,C)
        if arm==5:
            third=vel(F,u+.75*h*second,.75*h,C)
            u=u+h*((2/9)*a+(1/3)*second+(4/9)*third)
        else: u=u+h*(second if m==1 else a+(second-a)*(h/H))
        v=vel(F,u,h,C)
        y.index_copy_(0,ids,finish(u,v,arm,0 if arm==5 else 9))
    return y

def sample(x,p,l,trace=None):
    if 'mode' not in p: return grouped_sample(F,x,methods,p,l,C,batch)
    return torch.cat([window(a,p,l[i],len(x),i*W,trace) for i,a in enumerate(x.split(W))])


def check_math():
    # Validate low-minus-high directional derivative on synthetic full-rank moments.
    global metric
    from quality import Distance
    saved=metric
    rng=np.random.default_rng(22)
    try:
        metric=Distance(np.zeros(6),np.eye(6))
        a,b=rng.normal(size=(2,96,6)); n=len(a)
        mu=a.mean(0); raw=a.T@a/n
        def val(e):
            m=mu+e*(a[0]-b[0])/n
            q=raw+e*(np.outer(a[0],a[0])-np.outer(b[0],b[0]))/n
            return metric.moments_distance(m,n/(n-1)*(q-np.outer(m,m)))
        test=marginal(dict(lo=a,hi=b),gradient(a))[0]/n
        delta=(val(.0001)-val(-.0001))/.0002
        np.testing.assert_allclose(test,delta,atol=1e-7)
        return float(abs(test-delta))
    finally: metric=saved

def check_allocation(cells):
    n=W+13
    x=noise_panel(n,batch,811).to(D)
    for cell in cells:
        p=prepare(cell['policy'])
        m=p['m']; k=vel(F,x,0.,C)
        if m==2:
            s=x+H/2*k
            obs=signals(s,vel(F,s,H/2,C),H/2,k)
        else: obs=signals(x,k,0.,x)
        trace=[]
        got=sample(x,p,labels(p,n,91),trace)
        z=predict(obs,p['gate']).flatten()
        mask=allocate(z,p['budget'],p['rate'],labels(p,n,91))
        assert np.array_equal(np.sort(np.concatenate(trace)),np.flatnonzero(mask.cpu().numpy()))
        # Counterfactual replay on identical batches checks both formulae and assignment.
        for arm,ids in [(5,~mask),(6,mask)]:
            u,v,_=advance(x,k,m,arm)
            ref=finish(u,v,arm,0 if arm==5 else 9)
            if smoke: torch.testing.assert_close(got[ids],ref[ids],atol=1e-5,rtol=1e-5)
            elif (got[ids]-ref[ids]).abs().mean().item()>.001: raise ValueError('counterfactual replay mismatch')

def summary(full,names,tests,refs,anchor):
    def avg(k,x='fid'): return float(np.mean([r[k][x] for r in full]))
    rows=[]
    for k in names:
        b=by[k]['budget']
        rows.append(dict(name=k,budget=b,fid1=full[0][k]['fid'],fid2=full[1][k]['fid'],
                    mean_fid=avg(k),mean_ms=avg(k,'ms_image'),delta_vs_anchor=avg(k)-avg(anchor),
                    gain_vs_fixed=avg(refs[b])-avg(k)))
    write_csv(out/'summary.csv',rows)
    status('paired_timing')
    times=[]; checks=[]
    for k in tests:
        b=by[k]['budget']; matched=k.replace('gate','random')
        controls={anchor,refs[b],matched,refs[5.5]}
        for tol in (0.,.05):
            eligible=[a for a in fixed if a in names and all(r[a]['fid']<=r[k]['fid']+tol for r in full)]
            if eligible: controls.add(min(eligible,key=lambda a:(by[a]['budget'],avg(a))))
        for a in sorted(controls):
            for n,count in ([(32,2),(64,2)] if smoke else [(512,8),(4096,6)]):
                t=pair(k,a,n,count)['summary']
                times.append(t)
                write_csv(out/'timing.csv',times)
            delta=[r[k]['fid']-r[a]['fid'] for r in full]
            saved=[100*(1-r[k]['ms_image']/r[a]['ms_image']) for r in full]
            checks.append(dict(name=k,ref=a,delta1=delta[0],delta2=delta[1],nfe_pct=100*(1-b/by[a]['budget']),
                paired_pct=t['median_pct'],full_pct1=saved[0],full_pct2=saved[1],
                passed=not smoke and max(delta)<=.05 and t['median_pct']>=5 and
                t['wins']>=.75*t['blocks'] and min(saved)>=5))
            write_csv(out/'comparisons.csv',checks)

@torch.inference_mode()
def main():
    global fixed
    setup()
    if args.stage=='check': return
    if (out/'status.json').exists() and read_json(out/'status.json')['stage']=='complete_full':
        pack(); log('complete_full: existing run repacked'); return
    status('calibration')
    atomic_json(out/'gradient.json',dict(error=check_math()))
    fixed=[k for k in by if not k.startswith('context')]
    if all((out/f'cell_{m}_{b}.json').exists() for b in B for m in [1,2]): data=[]
    else: data=[panel(i) for i in range(4)]
    cells=[]
    for b in B:
        for m in (1,2):
            cell=run_cell(data,b,m)
            cells.append(cell)
            p=cell['policy']
            for mode in ['gate','random','shuffle']:
                name=p['name'].replace('gate',mode)
                by[name]=dict(p,name=name,mode=mode)
            write_csv(out/'oracle.csv',[x for c in cells for x in c['diagnostic']])
            write_csv(out/'validation.csv',[x for c in cells for x in c['validation']])
    del data
    freeze(out/'policies.json',by)
    check_allocation(cells)
    audit([p for p in by.values() if 'mode' in p])
    status('pilot')
    pilot=evaluate([k for k in by if not k.startswith('shuffle')],160 if smoke else 10000,SEEDS[0])
    def best(names): return min(names,key=lambda a:pilot[a]['fid'])
    refs={b:best([k for k in fixed if by[k]['budget']==b]) for b in B+[5.3,5.45,5.475]}
    anchor='pair_5.5' if smoke else 'pair_fixed_route_9'
    tests=[]; names=set(refs.values())|{anchor,'context_5.5'}
    if not smoke: names.update(['context_5.2','context_5.4','mix_5.5'])
    selection=[]
    for b in B:
        candidates=[c for c in cells if c['policy']['budget']==b]
        good=[c for c in candidates if c['best_gain']>0 and
            pilot[c['policy']['name']]['fid']<pilot[c['policy']['name'].replace('gate','random')]['fid']]
        k=best([c['policy']['name'] for c in (good or candidates)])
        rand=k.replace('gate','random')
        deploy=k if good and pilot[k]['fid']<pilot[refs[b]]['fid'] else refs[b]
        selection.append(dict(budget=b,candidate=k,matched=rand,reference=refs[b],selected=deploy,
                              fallback=deploy!=k))
        tests.append(k)
        names.update([k,rand,k.replace('gate','shuffle')])
    names=sorted(names)
    freeze(out/'selection.json',dict(names=names,tests=tests,primary=anchor,selection=selection))
    status('confirmation')
    full=[evaluate(names,320 if smoke else 50000,s) for s in SEEDS[1:]]
    summary(full,names,tests,refs,anchor)
    status('complete_full')

if __name__=='__main__': main()
