"""Measure quality-matched latency against extensively tuned fixed RK families."""
import argparse
import csv
import hashlib
import io
from itertools import zip_longest
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from followup import atomic_json, freeze, load_baseline, log, read_json, rig
from midpoint_adaptive import benchmark
from midpoint_router import sample_policy as router_sampler, ROUTES
from midpoint_search import smoke_run
from numerics import velocity
from quality import fid_job, sha
from reporting import write_csv


LOW_SEED, SELECT_SEED, PILOT_SEED, FULL_SEED, TIMING_SEED = 202690, 202691, 202692, 202693, 202694
PATTERNS = {
    5: [(2,2,1),(2,1,2),(1,2,2),(3,2),(2,3),(1,1,1,2),(1,1,2,1),(1,1,1,1,1)],
    6: [(2,2,2),(3,3),(1,1,2,2),(1,2,1,2),(2,1,1,2),(2,2,1,1),(3,1,2),(2,3,1),(1,3,2)],
    7: [(2,2,3),(2,3,2),(3,2,2),(2,2,2,1),(2,2,1,2),(2,1,2,2),(1,2,2,2)],
    8: [(2,2,2,2),(3,3,2),(3,2,3),(2,3,3),(1,2,2,3),(2,2,3,1)],
}


def method_id(method):
    return hashlib.sha256(json.dumps({k:v for k,v in method.items() if k!='name'},sort_keys=True).encode()).hexdigest()[:24]


def static_method(name, grid, orders, coefficients=None):
    grid=np.asarray(grid,dtype=np.float64)
    orders=list(orders)
    if coefficients is None:
        coefficients=[.5 if order==2 else 0. for order in orders]
        if orders[-1]==2: coefficients[-1]=.825
    if len(grid)!=len(orders)+1 or grid[0]!=0 or grid[-1]!=1 or not np.all(np.diff(grid)>0):
        raise ValueError('Invalid fixed time grid.')
    if len(coefficients)!=len(orders) or any(not .3<=c<=.95 for c,o in zip(coefficients,orders) if o==2):
        raise ValueError('Invalid RK2 stage coefficient.')
    return {'name':name,'kind':'static','solver':'mixed_rk','nfe':sum(orders),'grid':grid.tolist(),
            'orders':orders,'coefficients':list(coefficients)}


def previous_inputs(baseline,router):
    cfg,protocol,checkpoint,_,_=load_baseline(baseline)
    baseline_hash=sha(baseline)
    with zipfile.ZipFile(router) as z:
        prior=json.loads(z.read('config.json'))
        if (prior['version']!='midpoint-router-v8.0' or prior['sources']['v4_sha256']!=baseline_hash
                or prior['checkpoint']!=checkpoint or prior['fid_protocol']!=protocol or prior['routes']!=ROUTES):
            raise ValueError('Use matching v4 and v8.0 result archives.')
        used=set(cfg['fid_seeds'])|{prior[k] for k in ('train_seed','select_seed','confirm_seed','timing_seed')}
        if used & {LOW_SEED,SELECT_SEED,PILOT_SEED,FULL_SEED,TIMING_SEED}:
            raise ValueError('New seeds overlap earlier panels.')
        selection=json.loads(z.read('selection.json')); winners=selection['winners']
        old_rows=list(csv.DictReader(io.StringIO(z.read('confirm_metrics.csv').decode('utf-8'))))
        for method in [winners['fixed'],winners['mixture'],winners['router'],*prior['references']]:
            if not any(r['name']==method['name'] and int(r['fid_n'])==10000 and int(r['fid_seed'])==prior['confirm_seed']
                       and np.isfinite(float(r['fid'])) for r in old_rows):
                raise ValueError('Expected the completed v8.0 held-out confirmation.')
        budget=sum(int(r['network_calls']) for r in json.loads(z.read('panel_costs.json')))
        t1=prior['t1']; u,a,b=ROUTES[winners['fixed']['route']]
        anchors={6:static_method('v80_fixed_anchor_6',[0.,t1,u,1.],[2,2,2],[.5,a,b]),
                 8:static_method('v72_fixed_anchor_8',prior['references'][1]['legacy']['grid'],[2]*4,[.5,.5,.5,.85])}
        refs=[dict(winners['router'],name='router_6'),dict(winners['mixture'],name='mixture_6'),
              dict(winners['fixed'],name='v80_fixed_6'),dict(winners['router'],name='router_shuffle1_6',shift=1),
              prior['references'][1]]
        top_prior=sorted(range(len(ROUTES)),key=lambda i:selection['select_fixed'][i])[:4]
        previous_routes=[static_method(f'prior_route_{i}',[0.,t1,ROUTES[i][0],1.],[2,2,2],
                                       [.5,ROUTES[i][1],ROUTES[i][2]]) for i in top_prior]
    if budget<=0: raise ValueError('Bad calibration budget.')
    return cfg,protocol,checkpoint,anchors,refs,previous_routes,budget,{'v4_sha256':baseline_hash,'v80_sha256':sha(router)}


@torch.inference_mode()
def sample_fixed(field,x,method,chunk,initial_velocity=None):
    for index,(t,end,order,c) in enumerate(zip(method['grid'][:-1],method['grid'][1:],method['orders'],method['coefficients'])):
        h=end-t
        k1=initial_velocity if index==0 and initial_velocity is not None else velocity(field,x,t,chunk)
        if order==1:
            x=x+h*k1
        elif order==2:
            k2=velocity(field,x+c*h*k1,t+c*h,chunk)
            x=x+h*(k2 if c==.5 else k1+(k2-k1)/(2*c))
        elif order==3:
            # The third-order Bogacki-Shampine formula uses interior stages, avoiding a query at t=1.
            k2=velocity(field,x+.5*h*k1,t+.5*h,chunk)
            k3=velocity(field,x+.75*h*k2,t+.75*h,chunk)
            x=x+h*((2/9)*k1+(1/3)*k2+(4/9)*k3)
        else:
            raise ValueError('Unsupported integration formula.')
    return x


def sample_policy(field,x,method,chunk):
    return sample_fixed(field,x,method,chunk) if method['kind']=='static' else router_sampler(field,x,method,chunk)


def grid_for(steps,anchors):
    source=anchors[6 if steps<=3 else 8]['grid']
    return np.interp(np.linspace(0,1,steps+1),np.linspace(0,1,len(source)),source)


def initial_candidates(nfe,anchors,previous_routes):
    candidates=[]
    if nfe in anchors: candidates.append(anchors[nfe])
    if nfe==6: candidates.extend(previous_routes)
    for shape in ('anchored','power','uniform'):
        for index,orders in enumerate(PATTERNS[nfe]):
            u=np.linspace(0.,1.,len(orders)+1)
            grid={'anchored':grid_for(len(orders),anchors),'power':1-(1-u)**1.75,'uniform':u}[shape]
            candidates.append(static_method(f'{nfe}_{shape}_{index}',grid,orders))
    # All midpoint where feasible plus conservative final-stage alternatives.
    if nfe in anchors:
        for c in (.5,.7,.775,.85,.9):
            coeff=[.5]*(nfe//2); coeff[-1]=c
            candidates.append(static_method(f'{nfe}_anchor_last_{c:g}',anchors[nfe]['grid'],[2]*(nfe//2),coeff))
    return list({method_id(m):m for m in candidates}.values())


def neighbors(method):
    grid=np.asarray(method['grid']); coeff=method['coefficients']; orders=method['orders']
    for frac,step in ((.18,.075),(.32,.15),(.09,.035)):
        time_candidates=[]; stage_candidates=[]
        for i in range(len(grid)-2,0,-1):
            radius=frac*min(grid[i]-grid[i-1],grid[i+1]-grid[i])
            for direction in (-1,1):
                changed=grid.copy(); changed[i]+=direction*radius
                time_candidates.append(static_method(f'neighbor_t{i}_{direction}_{frac:g}',changed,orders,coeff))
        for i in range(len(orders)-1,-1,-1):
            if orders[i]==2:
                for direction in (-1,1):
                    value=round(float(np.clip(coeff[i]+direction*step,.35,.95)),5)
                    changed=list(coeff); changed[i]=value
                    stage_candidates.append(static_method(f'neighbor_c{i}_{value:g}',grid,orders,changed))
        for pair in zip_longest(time_candidates,stage_candidates):
            yield from (candidate for candidate in pair if candidate is not None)


def evaluate(directory,field,feature,metric,method,device,cfg,seed,block_fid=False):
    directory.mkdir(exist_ok=True)
    sid=method_id(method); path=directory/f'{sid}.json'
    if path.exists():
        row=read_json(path)
        log(f'Reused {method["name"]}')
    else:
        log(f'Evaluating {method["name"]}: {method["nfe"]} NFE, {cfg["fid_n"]} images')
        feature_parts=[]
        def capture(images):
            out=feature(images)
            feature_parts.append(out.detach().float().cpu().numpy())
            return out
        # Legacy router policies do not need grid internally; fid_job uses the sampler argument.
        job=dict(method,grid=method.get('grid',method['legacy']['grid'] if method['kind']=='legacy' else [0.,1.]))
        row=fid_job(field,capture if block_fid else feature,metric,job,device,cfg,seed,log,sampler=sample_policy)
        if block_fid:
            panel=np.concatenate(feature_parts)
            row['block_fids']=[float(metric(array)) for array in np.array_split(panel,5)]
        atomic_json(path,row)
    if row['fid_n']!=cfg['fid_n'] or row['fid_seed']!=seed or not np.isfinite(row['fid']):
        raise ValueError('Cached FID does not match protocol.')
    return {'name':method['name'],'kind':method['kind'],'nfe':method['nfe'],'method_id':sid,**row}


def query_cost(n, budget, cfg):
    return budget*(n+(min(n,cfg['fid_batch']) if cfg['warmup'] else 0))


def tune_budget(output,nfe,field,feature,metric,device,cfg,anchors,previous_routes,cap,low_n,select_n):
    directory=output/f'fixed_{nfe}_search'; directory.mkdir(exist_ok=True)
    selection_path=directory/'selection.json'
    if selection_path.exists(): return read_json(selection_path)
    full_count=6
    count=(cap-full_count*query_cost(select_n,nfe,cfg))//query_cost(low_n,nfe,cfg)
    seeds=initial_candidates(nfe,anchors,previous_routes)
    methods=[]; rows=[]; seen=set()
    for i in range(count):
        if i<len(seeds): method=seeds[i]
        else:
            order=sorted(range(len(rows)),key=lambda j:rows[j]['fid'])
            # Search around several good families, preserving the best incumbent.
            head=order[:3]; rotation=(i-len(seeds))%len(head)
            order=head[rotation:]+head[:rotation]+order[3:]
            method=next(m for j in order for m in neighbors(methods[j]) if method_id(m) not in seen)
        method=dict(method,name=f'screen_{nfe}_{i:03d}_{method["name"]}')
        methods.append(method); seen.add(method_id(method))
        rows.append(evaluate(directory/'low_cache',field,feature,metric,method,device,dict(cfg,fid_n=low_n),LOW_SEED))
    ranked=sorted(range(len(rows)),key=lambda j:rows[j]['fid'])
    finalists=[]
    if nfe in anchors:
        finalists.append(anchors[nfe])
    for i in ranked:
        if method_id(methods[i]) not in {method_id(m) for m in finalists}:
            finalists.append(methods[i])
        if len(finalists)==full_count: break
    selected_rows=[evaluate(directory/'select_cache',field,feature,metric,m,device,dict(cfg,fid_n=select_n),SELECT_SEED) for m in finalists]
    winner_idx=min(range(len(selected_rows)),key=lambda j:selected_rows[j]['fid'])
    winner=dict(finalists[winner_idx],name=f'tuned_fixed_{nfe}')
    calls=sum(r['total_generation_nfe']+r['warmup_generation_nfe'] for r in rows+selected_rows)
    assert calls<=cap
    result={'winner':winner,'low_rows':[dict(row,method=m) for row,m in zip(rows,methods)],
            'selection_rows':[dict(row,method=m) for row,m in zip(selected_rows,finalists)],
            'cost':{'nfe':nfe,'low_queries':len(rows),'selection_queries':len(selected_rows),'network_calls':calls,
                    'cap':cap,'seconds':sum(r['total_seconds'] for r in rows+selected_rows)}}
    atomic_json(selection_path,result)
    log(f'{nfe} NFE fixed winner: {winner}; selection FID {selected_rows[winner_idx]["fid"]:.5f}')
    return result


def pilot_trigger(rows):
    by={r['name']:r['fid'] for r in rows}; target=by['router_6']
    lower=min(by[n] for n in ('tuned_fixed_5','tuned_fixed_6','v80_fixed_6','mixture_6'))
    upper=min(by['tuned_fixed_7'],by['tuned_fixed_8'])
    return {'router_fid':target,'best_nonadaptive_le6':lower,'best_fixed_7_or_8':upper,
            'promising':lower>target-.1 and upper<=target+.1}


def summarize(output,methods,rows,timing,stage):
    by={r['name']:r for r in rows}; router=by['router_6']
    ratios={'router_6':1.}; ms={}
    for row in timing:
        ratios[row['right']]=1/(1-row['median_paired_reduction_pct']/100)
        ms[row['right']]=row['right_median_ms']
    ms['router_6']=float(np.median([r['left_median_ms'] for r in timing]))
    points=[]
    for method in methods:
        name=method['name']
        if name not in by or name not in ratios: continue
        points.append({'name':name,'nfe':method['nfe'],'kind':method['kind'],'fid':by[name]['fid'],'fid_n':by[name]['fid_n'],
                       'median_ms_per_image':ms[name],'relative_latency_to_router':ratios[name]})
    for point in points:
        point['pareto_nondominated']=not any(p['relative_latency_to_router']<=point['relative_latency_to_router'] and p['fid']<=point['fid']
                and (p['relative_latency_to_router']<point['relative_latency_to_router'] or p['fid']<point['fid']) for p in points)
    write_csv(output/f'{stage}_frontier.csv',points)
    comparisons=[]
    for family in ('fixed','fixed_and_mixture'):
        eligible=[p for p in points if p['kind'] in (('static','fixed') if family=='fixed' else ('static','fixed','mixture'))]
        for tolerance in (0.,.05,.1,.2):
            candidates=[p for p in eligible if p['fid']<=router['fid']+tolerance]
            best=min(candidates,key=lambda p:p['relative_latency_to_router']) if candidates else None
            comparisons.append({'baseline_family':family,'router_fid':router['fid'],'fid_tolerance':tolerance,
                                'baseline':best['name'] if best else None,'baseline_fid':best['fid'] if best else None,
                                'baseline_nfe':best['nfe'] if best else None,
                                'paired_latency_reduction_pct':100*(1-1/best['relative_latency_to_router']) if best else None})
    write_csv(output/f'{stage}_quality_match.csv',comparisons)


def self_check(anchors):
    x=torch.randn((3,3072),generator=torch.Generator().manual_seed(71))
    for nfe,patterns in PATTERNS.items():
        for orders in patterns:
            method=static_method('test',grid_for(len(orders),anchors),orders)
            calls=[0]
            def field(y,t):
                calls[0]+=len(y); return torch.full_like(y,.2)
            result=sample_fixed(field,x,method,2)
            assert calls[0]==nfe*len(x)
            torch.testing.assert_close(result,x+.2,atol=1e-6,rtol=1e-6)
    # Verify the interior RK3 convergence order on x'=x.
    errors=[]
    for steps in (4,8,16):
        method=static_method('check',np.linspace(0.,1.,steps+1),[3]*steps)
        result=sample_fixed(lambda x,t:x,torch.ones((1,1),dtype=torch.float64),method,1)
        errors.append(abs(float(result)-np.e))
    assert all(a/b>6 for a,b in zip(errors[:-1],errors[1:])),errors
    return {'nfe_check':True,'constant_field_check':True,'rk3_convergence_errors':errors}


def archive_results(output):
    path=output/'fm-midpoint-frontier-results.zip'; temp=output/'.fm-midpoint-frontier-results.zip.tmp'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(output.rglob('*')):
            if file.is_file() and file.suffix in ('.json','.csv'):
                z.write(file,file.relative_to(output))
    temp.replace(path); log(f'RESULTS_READY {path.resolve()}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('run','screen','confirm','smoke'))
    parser.add_argument('--baseline',type=Path,default=Path('fm-v4-pilot/fm-v4-results.zip'))
    parser.add_argument('--router',type=Path,default=Path('fm-midpoint-router/fm-midpoint-router-results.zip'))
    parser.add_argument('--out',type=Path); parser.add_argument('--device')
    parser.add_argument('--checkpoint-dir',type=Path,default=Path('fm-checkpoints'))
    parser.add_argument('--fid-cache',type=Path,default=Path('fm-checkpoints/fid'))
    parser.add_argument('--cifar-root',type=Path,default=Path('fm-checkpoints/cifar10'))
    parser.add_argument('--no-download',action='store_true')
    parser.add_argument('--pilot-only',action='store_true',help='Stop after the independent 10k pilot.')
    parser.add_argument('--force-full',action='store_true',help='Run the 50k check regardless of the pilot gate.')
    args=parser.parse_args(); smoke=args.stage=='smoke'
    if smoke:
        cfg,protocol,checkpoint,_,sources=smoke_run()
        anchors={6:static_method('v80_fixed_anchor_6',[0,.366,.88,1],[2]*3,[.5,.5,.825]),
                 8:static_method('v72_fixed_anchor_8',[0,.27,.623,.949,1],[2]*4,[.5,.5,.5,.85])}
        prior_fixed={'name':'v80_fixed_6','kind':'fixed','nfe':6,'route':17,'t1':.366}
        selector={'nfe':6,'shortlist':[1,13,17],'dims':[3],'mean':[.05],'std':[.05],'weight':[[1.,-1.,.1]],'bias':[0.,0.,0.],
                  'assignment':'argmax','shift':0,'t1':.366}
        refs=[dict(selector,name='router_6',kind='router'),dict(selector,name='mixture_6',kind='mixture',assignment='cdf'),
              prior_fixed,dict(selector,name='router_shuffle1_6',kind='router',shift=1),
              dict(anchors[8],name='v72_adaptive_8')]
        previous_routes=[anchors[6]]; cap=10000
    else:
        cfg,protocol,checkpoint,anchors,refs,previous_routes,cap,sources=previous_inputs(args.baseline,args.router)
    device=torch.device(args.device or ('cpu' if smoke else 'cuda'))
    if device.type=='cuda' and not torch.cuda.is_available(): parser.error('CUDA unavailable.')
    torch.set_num_threads(cfg['cpu_threads']); torch.set_float32_matmul_precision('highest')
    if device.type=='cuda': torch.backends.cudnn.allow_tf32=False
    checks=self_check(anchors)
    low_n,select_n,pilot_n,full_n,blocks=(24,48,40,80,2) if smoke else (1024,4096,10000,50000,20)
    output=args.out or Path('fm-midpoint-frontier-smoke' if smoke else 'fm-midpoint-frontier'); output.mkdir(parents=True,exist_ok=True)
    winners_path=output/'winners.json'
    if args.stage=='confirm' and not winners_path.exists(): parser.error('Run screen first, using the same output directory.')
    freeze(output/'config.json',{'version':'midpoint-frontier-v8.1','sources':sources,'checkpoint':checkpoint,'fid_protocol':protocol,
           'anchors':{str(k):v for k,v in anchors.items()},'references':refs,'patterns':{str(k):[list(p) for p in v] for k,v in PATTERNS.items()},
           'calibration_cap':cap,'local_search':'interleaved_time_and_stage_neighbors','low_n':low_n,'select_n':select_n,'pilot_n':pilot_n,'full_n':full_n,'low_seed':LOW_SEED,
           'select_seed':SELECT_SEED,'pilot_seed':PILOT_SEED,'full_seed':FULL_SEED,'timing_seed':TIMING_SEED,'timing_blocks':blocks,
           'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,'device':str(device),
                      'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'dtype':cfg['dtype'],
                      'fid_batch':cfg['fid_batch'],'chunk':cfg['chunk'],'warmup':cfg['warmup']}})
    atomic_json(output/'self_check.json',checks)
    field,feature,metric=rig(cfg,protocol,checkpoint,args,device)
    if smoke:
        base=field; field=lambda x,t:base(x,t[:,None] if torch.is_tensor(t) else t)
    if args.stage!='confirm':
        results=[tune_budget(output,nfe,field,feature,metric,device,cfg,anchors,previous_routes,cap,low_n,select_n) for nfe in (5,6,7,8)]
        atomic_json(winners_path,{str(r['winner']['nfe']):r['winner'] for r in results})
        write_csv(output/'search_costs.csv',[r['cost'] for r in results])
    if args.stage!='screen':
        winners=read_json(winners_path)
        methods=[*winners.values(),*refs]
        if any(m['name']=='router_6' for m in methods):
            router=next(m for m in methods if m['name']=='router_6')
        else: raise ValueError('Missing frozen router.')
        pilot=[evaluate(output/'pilot_cache',field,feature,metric,m,device,dict(cfg,fid_n=pilot_n),PILOT_SEED) for m in methods]
        write_csv(output/'pilot_metrics.csv',pilot)
        gate=pilot_trigger(pilot)
        full=not args.pilot_only and (gate['promising'] or args.force_full or smoke)
        stage='full' if full else 'pilot'
        if full:
            # All fixed and unconditional alternatives remain in the independent 50k check.
            rows=[evaluate(output/'full_cache',field,feature,metric,m,device,dict(cfg,fid_n=full_n),FULL_SEED,True) for m in methods]
            write_csv(output/'full_metrics.csv',[{k:v for k,v in row.items() if k!='block_fids'} for row in rows])
            write_csv(output/'full_blocks.csv',[{'name':row['name'],'nfe':row['nfe'],'block':i+1,'fid':value}
                      for row in rows for i,value in enumerate(row['block_fids'])])
        else: rows=pilot
        atomic_json(output/'status.json',{'pilot_gate':gate,'full_confirmation':full,'analysis_stage':stage})
        raw,summaries=[],[]
        for method in methods:
            if method['name']==router['name']: continue
            details,summary=benchmark(f'router_vs_{method["name"]}',router,method,field,device,cfg,blocks,
                                      sampler=sample_policy,seed=TIMING_SEED)
            raw.extend(details); summaries.append(summary)
        write_csv(output/'timing_raw.csv',raw); write_csv(output/'timing_summary.csv',summaries)
        summarize(output,methods,pilot,summaries,'pilot')
        if full: summarize(output,methods,rows,summaries,'full')
    archive_results(output)


if __name__=='__main__':
    main()
