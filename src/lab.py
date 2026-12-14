"""OT-CFM lab: fixed, AB and adaptive solvers."""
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
SEEDS=[205001,205002]
def quota(b,n,start=0,total=None):
    if total is not None and start+n<=total:
        def cum(i):
            return round((b-5)*i) if i==total else round((b-5)*i/C)*C
        if total%W==0 or total%W>=C*3:
            return cum(start+n)-cum(start)
    return round((b-5)*(start+n))-round((b-5)*start)

def embed(y):
    if not torch.isfinite(y).all(): raise ValueError('nonfinite image')
    pixels=(y.reshape(-1,3,32,32)*127.5+128).clamp(0,255).to(torch.uint8)
    return feature(pixels).float().cpu().numpy()

def evaluate(names,n,seed):
    rows=[]
    noise=noise_panel(n,batch,seed).to(D)
    for name in names:
        path=out/f'eval_{seed}_{name}.json'
        if not path.exists():
            log(f'{seed}: {name} x {n}')
            p=prepare(by[name]); l=labels(p,n,seed+500)
            actual=p['nfe']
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
        seed=205200+i+n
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
        if 'mode' in p: return p['nfe']
        return float(np.mean([methods[i]['nfe'] for i in assign(p['weights'],n,0)]))
    summary=dict(candidate=a,reference=b,n=n,blocks=blocks,left_nfe=actual(policies[0]),
                 right_nfe=actual(policies[1]),median_pct=float(np.median(g)),
                 q25=float(np.quantile(g,.25)),q75=float(np.quantile(g,.75)),wins=int(sum(g>0)))
    log(f'{n} {a} vs {b} median reduction {np.median(g):.3f}%')
    result=dict(summary=summary,raw=rows)
    atomic_json(path,result)
    return result

def pack(filename='fm-lab-results.zip'):
    tmp=out/'results.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.suffix in ('.json','.csv','.png') and not f.name.startswith('fit_'): z.write(f,f.relative_to(out))
    tmp.replace(out/filename)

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
    out=args.out or Path('fm-lab'+('-smoke' if smoke else ''))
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
    freeze(out/'config.json',dict(version='lab-1',sources=sources,n=N,window=W,seeds=SEEDS,train_select=[205101,205102],
        smoke=smoke,gpu=torch.cuda.get_device_name(D) if D.type=='cuda' else 'cpu',torch=str(torch.__version__),
        chunk=C,batch=batch,low=C5,high=ROUTES,grid=[5,6,10],protocol=protocol,checkpoint=checkpoint))
    A=torch.tensor(C5,device=D); R=torch.tensor(ROUTES,device=D)
    F,feature,metric=rig(cfg,protocol,checkpoint,args,D)
    if smoke:
        raw=F
        F=lambda x,t:raw(x,t.reshape(-1,1) if torch.is_tensor(t) else t)





def prepare(p): return p
def labels(p,n,seed): return None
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

from matched_ab import prepare_prefix, finish as ab6
from matched_ab_low_nfe import finish_ab5
from midpoint_router import train_snapshots,route_indices
from numerics import rk4
from PIL import Image, ImageDraw

def low_panel(seed):
    path=out/f'low_{seed}.npz'
    if not path.exists():
        fs=[]; obs=[]
        for i,x in enumerate(noise_panel(N,batch,seed).split(batch)):
            x=x.to(D)
            y,v,z=advance(x,vel(F,x,0.,C),1,5)
            fs.append(np.stack([embed(finish(y,v,5,k)) for k in range(len(A))]))
            obs.append(z.cpu().numpy())
            if i%16==0: log(f'RK32 calibration {seed}: {i*batch}/{N}')
        with path.with_suffix('.tmp').open('wb') as stream:
            np.savez(stream,f=np.concatenate(fs,1),z=np.concatenate(obs))
        path.with_suffix('.tmp').replace(path)
    with np.load(path) as a: return a['f'],a['z']

def learn5():
    path=out/'selector5.json'
    if path.exists(): return read_json(path)['policies']
    f,z=low_panel(205101)
    v,h=low_panel(205102)
    scores=[float(metric(q)) for q in f]
    shortlist=sorted(range(len(scores)),key=scores.__getitem__)[:5]
    if 0 not in shortlist: shortlist[-1]=0
    def score(p):
        ids=torch.cat([route_indices(p,q) for q in torch.from_numpy(h).split(batch)]).numpy()
        return float(metric(v[ids,np.arange(N)]))
    fixed=[float(metric(q)) for q in v]
    which=int(np.argmin(fixed))
    plans=[dict(name='bestStage5',kind='fixed',route=which,nfe=5)]
    records=[]
    for kind,name in [('mixture','global5'),('router','adaptive5')]:
        with torch.inference_mode(False):
            r=train_snapshots(f,z,metric,shortlist,scores,kind,D)
        pool=[]
        for model in r['snapshots']:
            if kind=='router' and model['step']==0: continue
            for rule in (['cdf'] if kind=='mixture' else ['cdf','argmax']):
                p=dict(model,name=name,assignment=rule,nfe=5)
                value=score(p)
                pool.append((value,p))
                records.append(dict(name=name,rule=rule,step=p['step'],fid=value))
        value,p=min(pool,key=lambda a:a[0])
        plans.append(p)
    plans.append(dict(plans[-1],name='shuffle5',shift=1))
    atomic_json(path,dict(policies=plans,train=scores,validation=fixed,candidates=records,
                          features='first ten of signals after fourth evaluation',shortlist=shortlist))
    return plans

def sample(x,p,l):
    name=p['name']
    def sub(u):
        if name.startswith('Euler'):
            n=p['nfe']
            for i in range(n): u=u+vel(F,u,i/n,C)/n
            return u
        if name.startswith('AB'):
            fn=ab6 if p['nfe']==6 else finish_ab5
            return fn(F,prepare_prefix(F,u,T,C),T,ROUTES[14],name[:3].lower(),C)
        if name in ('global5','adaptive5','shuffle5','bestStage5'):
            y,v,z=advance(u,vel(F,u,0.,C),1,5)
            return finish(y,v,5,route_indices(p,z))
        return sample_policy(F,u,p,C)
    return torch.cat([sub(u) for u in x.split(batch)])

def diagnostics(names):
    n=16 if smoke else 256
    x=noise_panel(n,batch,205201).to(D)
    y=x.clone()
    for i in range(32): y=rk4(F,y,i/32,1/32,C)
    rows=[]
    board=Image.new('RGB',(135+8*80,len(names)*81),'white')
    draw=ImageDraw.Draw(board)
    for i,name in enumerate(names):
        a=sample(x,by[name],None)
        err=(a-y).square().mean(1).sqrt().cpu().tolist()
        rows+=[dict(name=name,index=j,rms=e) for j,e in enumerate(err)]
        draw.text((5,i*81+32),name,fill='black')
        for j,pix in enumerate((a[:8].reshape(-1,3,32,32)*127.5+128).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()):
            board.paste(Image.fromarray(pix).resize((78,78),Image.Resampling.NEAREST),(135+80*j,i*81))
    board.save(out/'samples.png')
    write_csv(out/'rms.csv',rows)

def check(plans):
    global F
    old=F
    x=noise_panel(batch,batch,205999).to(D)
    counts={}
    try:
        for p in plans:
            k=p['name']
            calls=[]
            def count(a,t):
                calls.append(len(a))
                return old(a,t)
            F=count
            got=sample(x,p,None)
            F=old
            counts[k]=sum(calls)/batch
            if counts[k]!=p['nfe'] or not torch.isfinite(got).all(): raise ValueError(k)
            if k=='RK32':
                y,v,_=advance(x,vel(F,x,0.,C),1,5)
                torch.testing.assert_close(got,finish(y,v,5,0),rtol=1e-4,atol=2e-5)
                if not smoke: torch.testing.assert_close(got,sample_policy(F,x,methods[0],C))
            if k=='route14':
                torch.testing.assert_close(got,ab6(F,prepare_prefix(F,x,T,C),T,ROUTES[14],'rk2',C),rtol=1e-4,atol=2e-5)
    finally: F=old
    return counts

def reuse():
    sources=[]
    if args.no_reuse: return
    now=read_json(out/'config.json')
    for folder,version,grid in [('fm-rk-benchmark','rk-benchmark-2',[5,6,10]),('fm-rk-audit','rk-audit-1',[5,6])]:
        root=Path(folder+('-smoke' if smoke else ''))
        if not (root/'solvers.json').exists(): continue
        prev=read_json(root/'config.json')
        if prev!=dict(now,version=version,grid=grid,train_select=[]): continue
        for k,p in read_json(root/'solvers.json').items():
            if by.get(k)!=p: continue
            for seed in SEEDS:
                file=f'eval_{seed}_{k}.json'
                if not (root/file).exists() or (out/file).exists(): continue
                r=read_json(root/file)
                if (r['name'],r['seed'],r['actual_nfe'],r['n'])==(k,seed,p['nfe'],128 if smoke else 50000):
                    atomic_json(out/file,r)
                    sources.append(str(root/file))
    if sources: atomic_json(out/'reused.json',dict(previous_timings=sources))
    log(f'Reused {len(sources)} earlier rows; paired timings are measured separately')

def report(names,tag,pairs):
    log(tag)
    rows=[]
    for seed in SEEDS:
        sub=[k for k in names if not (out/f'eval_{seed}_{k}.json').exists()]
        if sub: evaluate(sub if seed==SEEDS[0] else sub[::-1],128 if smoke else 50000,seed)
        rows.append({k:read_json(out/f'eval_{seed}_{k}.json') for k in names})
        write_csv(out/f'metrics_{seed}.csv',list(rows[-1].values()))
    avg=lambda k,field:float(np.mean([r[k][field] for r in rows]))
    write_csv(out/'summary.csv',[dict(name=k,nfe=by[k]['nfe'],fid1=rows[0][k]['fid'],fid2=rows[1][k]['fid'],
          mean_fid=avg(k,'fid'),mean_ms=avg(k,'ms_image')) for k in names])
    write_csv(out/'paired.csv',[pair(a,b,64 if smoke else 4096,2 if smoke else 6)['summary'] for a,b in pairs])
    diagnostics(names)
    status(tag+'_done')
    if tag=='core':
        pack('core-only.zip')


@torch.inference_mode()
def main():
    global by,F
    setup()
    if args.stage=='check': return
    from midpoint_frontier import static_method
    plans=[static_method('Euler'+str(n),np.linspace(0,1,n+1),[1]*n) for n in [5,6,10]]
    plans += [static_method('half_mid',[0,.5,1],[3,2],[0,.5]),
              static_method('half_825',[0,.5,1],[3,2],[0,.825]),
              static_method('split_mid',[0,H,1],[3,2],[0,.5]),
              static_method('RK32',[0,H,1],[3,2],[0,.825]),
              static_method('route1',[0,T,.76,1],[2,2,2],[.5,.5,.85]),
              static_method('midpoint6',[0,1/3,2/3,1],[2,2,2],[.5,.5,.5]),
              static_method('tuned6',[0,T,.832912,1],[2,2,2],[.5,.5,.8])]
    plans.extend([
        static_method('reverse23',[0,.5,1],[2,3],[.5,0]),
        static_method('grid6',[0,T,.832912,1],[2]*3,[.5]*3),
        static_method('stage6',[0,1/3,2/3,1],[2]*3,[.5,.5,.8]),
        static_method('route14',[0,T,.92,1],[2]*3,[.5,.65,.75])])
    plans=[dict(p,budget=p['nfe'],mode='static') for p in plans]
    plans.extend([dict(router,name='adaptive6',shift=0),dict(router,name='shuffle6',shift=1)])
    plans.extend([dict(name=f'AB{k}_{n}',kind='ab',nfe=n,route=14) for k in (2,3) for n in (5,6)])
    by={p['name']:dict(p,budget=p['nfe'],mode=p.get('mode','frozen')) for p in plans}
    freeze(out/'core.json',by)
    if (out/'status.json').exists() and read_json(out/'status.json')['stage']=='complete_full':
        pack(); log('complete_full'); return
    counts=check(plans)
    atomic_json(out/'verified_nfe.json',counts)
    reuse()
    pairs=[('RK32',k) for k in ['Euler5','Euler6','Euler10','midpoint6','tuned6','half_mid','reverse23','AB3_5']]
    pairs.extend([('adaptive6','tuned6'),('AB2_6','route14'),('AB3_6','route14')])
    if not (out/'core-only.zip').is_file():
        status('core')
        report(list(by),'core',pairs)
    status('calibrating_5')
    extra=learn5()
    counts.update(check(extra))
    atomic_json(out/'verified_nfe.json',counts)
    by.update({p['name']:dict(p,budget=p['nfe'],mode=p.get('mode','frozen')) for p in extra})
    freeze(out/'solvers.json',by)
    pairs.extend([('adaptive5',k) for k in ['RK32','bestStage5','global5','midpoint6']])
    report(list(by),'all',pairs)
    status('complete_full')
if __name__=='__main__': main()
