"""Split independent attention heads in the compiler region graph.

Initially restricted to decode B=1,M=1,r0 (64 heads, D=512, topk=128).
The original register/TSM budgets and per-head reduction instruction graphs
are deliberately retained. This is a semantic DSL transform, not codegen.
"""
import argparse
import copy
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine/scripts'))
from gtsim_region_model import Program,Profile,default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_native import cache_factory,installed_library
from gtsim_region_parameters import describe

CASE='attn_decode_b1_s1_l8192_r0'

def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)

def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()
    p.write_bytes(gzip.compress(raw,mtime=0) if p.suffix=='.gz' else raw)

def intersect(ranges,allowed):
    result=[]
    for a,b in ranges:
        for c,d in allowed:
            if max(a,c)<min(b,d):result.append([max(a,c),min(b,d)])
    return result

def transform(base,h):
    assert h in (16,32,64)
    assert base['schema']=='gtsim.region.v2' and base['grid']==[1,1,1]
    assert len(base['phases'])==1 and base['phases'][0]['iterations']==1
    assert base['cta']['register_bytes']==251904 and base['cta']['tsm_bytes']==141312
    assert base['allocations']['global0']['bytes']==65536
    assert base['allocations']['global1']['bytes']==131072
    assert base['allocations']['global2']['bytes']==65536
    assert base['allocations']['global3']['bytes']==256
    assert base['allocations']['global4']['bytes']==512
    doc=copy.deepcopy(base)
    origins=base['analysis']['region_origins']
    regions={r['id']:r for r in base['phases'][0]['regions']}
    templates={t['id']:t for t in base['templates']}
    row_origins={'op6','op8','op10','op12','op13'}
    per_head=[]
    keep=set(regions)
    for rid,r in regions.items():
        if origins[rid] not in row_origins:continue
        score_views=[base['views'][v] for v in r['reads']+r['writes']
                     if base['views'][v]['allocation']=='buffer321']
        assert score_views and all(v['ranges']==score_views[0]['ranges'] for v in score_views)
        ranges=score_views[0]['ranges']
        assert len(ranges)==1 and ranges[0][1]-ranges[0][0]==256
        row=ranges[0][0]//256
        assert ranges[0][0]==row*256 and 0<=row<64
        if row>=h:keep.remove(rid)
        else:per_head.append(dict(region=rid,origin=origins[rid],local_head=row))
    assert len(per_head)==10*h
    # Retain the exact per-head physical reduction subgraphs. Preserve every
    # dependency path through deleted independent heads as a conservative edge.
    @lru_cache(None)
    def frontier(rid):
        if rid in keep:return frozenset([rid])
        return frozenset(x for dep in regions[rid]['depends'] for x in frontier(dep['region']))
    rewired=[]
    newregions=[]
    for r in doc['phases'][0]['regions']:
        if r['id'] not in keep:continue
        deps={}
        for edge in r['depends']:
            assert edge['distance']==0 and edge['event']=='complete' and edge['lanes']=='same'
            for rid in frontier(edge['region']):
                e=dict(edge,region=rid)
                if rid!=edge['region']:
                    e['view']=templates[r['template']]['view']
                    e['reason']='preserved dependency path through excluded independent head'
                    rewired.append([edge['region'],rid,r['id']])
                key=tuple(e[k] for k in ('region','distance','lanes','view','event'))
                deps[key]=e
        r['depends']=list(deps.values())
        newregions.append(r)
    doc['phases'][0]['regions']=newregions
    doc['templates']=[t for t in doc['templates'] if t['id'] in keep]
    doc['grid']=[64//h,1,1]
    # Global Q/O/Sink are disjoint head slices. KV/Idx are shared read-only
    # inputs and intentionally re-read by each head CTA.
    global_steps={'global0':h*512*2,'global2':h*512*2,'global3':h*4}
    allowed={
        'buffer440':[[0,h*512*4]], 'buffer321':[[0,h*64*4]],
        **{a:[[0,h*4]] for a in ('buffer542','buffer652','buffer614','buffer578','buffer667')},
        'physical144':[[0,h*512*2],[65536,131072],[131072,131072+h*64*2],[139264,141312]],
        **{a:[[0,n]] for a,n in global_steps.items()},
    }
    used={v for r in newregions for v in r['reads']+r['writes']}
    for name in used:
        v=doc['views'][name]
        a=v['allocation']
        if a in allowed:
            ranges=intersect(v['ranges'],allowed[a])
            assert ranges,(name,v)
            v['ranges']=ranges
            v['shape']=[sum(b-a for a,b in ranges)]
        if a in global_steps and h<64:v['shift']=[global_steps[a],0,0,0,0]
    scaled={'op0','op1','op2','op3','op9','op11','op14','op15','op18','op20','op21'}
    for t in doc['templates']:
        origin=origins[t['id']]
        if origin in ('op16','op19'):
            assert t['chunks']==256
            t['chunks']=h*4
        elif origin in ('op7','op17'):
            ops=t['operations']
            assert len(ops)==3 and ops[2]['kind']=='cube' and ops[2]['mnk'][0]==64
            # Only Q (QK) or probability (PV) is head-dependent; KV is full.
            ops[0]['bytes']=ops[0]['bytes']*h//64
            ops[2]['mnk'][0]=h
        elif origin in scaled:
            for op in t['operations']:
                if op['kind']=='vector':
                    assert op['elements']*h%64==0
                    op['elements']=op['elements']*h//64
                elif op['kind']=='port':op['bytes']=op['bytes']*h//64
                elif op['kind']=='memory':
                    a=op['allocation'];assert a in global_steps
                    op['ranges']=intersect(op['ranges'],allowed[a])
                    if h<64:op['shift']=[global_steps[a],0,0,0,0]
                    op['logical_bytes']=sum(b-a for a,b in op['ranges'])
                else:raise AssertionError((origin,op))
        else:
            assert origin in row_origins or origin in ('op4','op5')
    # No new capacity assumption or shortened reduction lane graph.
    assert doc['cta']==base['cta'] and doc['allocations']==base['allocations']
    for t in doc['templates']:
        if origins[t['id']] in row_origins:
            assert t==templates[t['id']]
    if h<64:
        doc['provenance']+='; independent-head CTA partition from exact compiler DSL'
        doc['assumptions'].append('Head partition retains original CTA resource budget and exact per-head SHFL/TSM graph; emitted partitioned machine code not available.')
    else:
        assert doc==base,'h64 must be an exact document identity control'
    audit=dict(heads_per_cta=h,original_heads=64,grid_equivalence=True,
        original_grid=base['grid'],candidate_grid=doc['grid'],
        output_unique_writer=True,output_domain_bytes=65536,
        per_head_subgraphs_retained=len(per_head),removed_independent_row_regions=len(regions)-len(keep),
        conservative_dependency_paths=len(rewired),resource_budget_unchanged=True,
        kv_idx_reads_duplicated=64//h,
        physical_limit='Original reduction lanes, scratch reuse and full CTA budget preserved; new Cube M-subtile emitted fragment mapping is not codegen-validated.')
    audit['identity_control']=h==64
    audit['region_head_witness']=per_head
    audit['cube_head_witness']=[dict(region=t['id'],origin=origins[t['id']],
        original_mnk=templates[t['id']]['operations'][-1]['mnk'],
        candidate_mnk=t['operations'][-1]['mnk'],
        mapping='global_head=cta_x*heads_per_cta+local_head; K order and N output dimension unchanged')
        for t in doc['templates'] if origins[t['id']] in ('op7','op17')]
    # Enumerated global output partition and global input head read coverage.
    for a,step in global_steps.items():
        segments=[(i*step,(i+1)*step) for i in range(64//h)]
        assert segments[0][0]==0 and segments[-1][1]==base['allocations'][a]['bytes']
        assert all(segments[i][1]==segments[i+1][0] for i in range(len(segments)-1))
    return doc,audit

def numerical(indices,h):
    import numpy as np
    def bf16(x):
        u=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
        return ((u+np.uint32(32767)+((u>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
    rng=np.random.default_rng(20261203)
    q=bf16(rng.standard_normal((64,512),dtype=np.float32))
    kv=bf16(rng.standard_normal((128,512),dtype=np.float32))
    sink=rng.standard_normal(64,dtype=np.float32)
    def execute(q,s,ids):
        maximum=np.full(len(q),-1e30,np.float32)
        denominator=np.zeros(len(q),np.float32)
        out=np.zeros((len(q),512),np.float32)
        with np.errstate(over='ignore',invalid='ignore'):
            for begin in range(0,len(ids),64):
                idx=np.asarray(ids[begin:begin+64],dtype=np.int64)
                v=kv[np.maximum(idx,0)].copy();v[idx<0]=0
                scores=np.einsum('hd,kd->hk',q,v,optimize=False)*np.float32(512**-.5)
                scores[:,idx<0]=-np.inf
                new=np.maximum(maximum,scores.max(axis=1))
                alpha=np.exp(maximum-new)
                weights=np.exp(scores-new[:,None])
                denominator=denominator*alpha+weights.sum(axis=1,dtype=np.float32)
                probabilities=bf16(weights)
                out=out*alpha[:,None]+np.einsum('hk,kd->hd',probabilities,v,optimize=False)
                maximum=new
            denominator=denominator+np.exp(s-maximum)
            return bf16(out/denominator[:,None])
    variants={'original':list(indices),'duplicates':list(indices),'invalid_tail':list(indices),'all_invalid':[-1]*128}
    variants['duplicates'][5:12]=[int(indices[0])]*7
    variants['invalid_tail'][-17:]=[-1]*17
    checks=[]
    for name,ids in variants.items():
        expected=execute(q,sink,ids)
        actual=np.concatenate([execute(q[k:k+h],sink[k:k+h],ids) for k in range(0,64,h)])
        assert np.array_equal(actual.view(np.uint32),expected.view(np.uint32)),name
        checks.append(dict(input=name,elements=int(actual.size),bitwise_equal=True,max_abs_error=0.0))
    return dict(seed=20261203,reference='source-order online softmax and BF16 probability/output rounding',checks=checks,
                floating_inputs='seeded BF16; archived workload supplies actual integer gather indices only',
                algebraic_basis='Each head uses only its own q/sink/online state/output and shared read-only KV/indices; no cross-head reduction.')

def main(h,simulate):
    folder=ROOT/'cases'/CASE
    base=read(folder/'baseline.region.json.gz')
    doc,audit=transform(base,h)
    inputs=read(ROOT/'source'/CASE/'tile_inputs.json')
    audit['numerical']=numerical(inputs['topk_idxs'],h)
    profile=Profile(default_profile(),model='basic')
    historical=read(ROOT/'source'/CASE/'report.json')
    assert describe(profile)==historical['effective_parameters']
    program=Program(doc,profile)
    summary=program.summary()
    control=read(folder/'baseline.result.json.gz')
    audit['work']=summary['work'];audit['baseline_work']=control['work']
    # Cube arithmetic covers exactly the same heads and the same key blocks.
    def cube_flops(d):
        return d['grid'][0]*sum(t['chunks']*2*o['mnk'][0]*o['mnk'][1]*o['mnk'][2]
             for t in d['templates'] for o in t['operations'] if o['kind']=='cube')
    assert cube_flops(doc)==cube_flops(base)
    audit['cube_flops_equal']=True
    assert profile.values['cube.bfloat16.float32'].split()[:3]==['16','16','16']
    assert h%16==0
    audit['configured_cube_tile_aligned']=True
    audit['validation_scope']='GTSim basic semantic DSL and same-input full grid; no partitioned machine-code or chip-speedup claim'
    audit['eligibility_reason']='Independent-head factorization; legal 16-row Cube tile; exact preserved per-head reduction/scratch graph; conservative full CTA resources; BF16 numeric reference and complete output partition.'
    digest=hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest()
    target=folder/'exploratory'/('head'+str(h))
    save(target.with_suffix('.region.json.gz'),doc)
    save(target.with_suffix('.audit.json'),dict(audit,dsl_sha256=digest,eligible=True,passed=True,parameters_equal=True))
    print('validated',h,'regions',len(doc['templates']),'grid',doc['grid'],flush=True)
    if not simulate:return
    lanes=defaultdict(list)
    def trace(e):
        if e['event']=='service':
            for key in e['work_cycles']:
                if not key.startswith('private:'):lanes[key].append([e['cycle']/1300,e['end']/1300])
    began=time.monotonic()
    lib=installed_library()
    timing=Simulator(program,trace=trace,trace_ctas=[0],cache_factory=cache_factory(lib) if lib else None).run()
    result=dict(case=CASE,mode='head'+str(h),microseconds=timing['microseconds'],cycles=timing['cycles'],
        baseline_us=control['microseconds'],gain_pct=100*(1-timing['microseconds']/control['microseconds']),
        grid=doc['grid'],work=summary['work'],physical_service_cycles=summary['physical_service_cycles'],
        lanes=lanes,profile_sha256=profile.sha256,program_sha256=digest,seconds=time.monotonic()-began,
        eligible=True,parameters_equal=True,historical_us=historical['microseconds'],memory_stats=timing.get('memory_stats'),
        qualification='GTSim semantic head partition and numeric reference verified; partitioned emitted instructions and chip speedup not verified')
    save(target.with_suffix('.result.json.gz'),result)
    print(h,'us',result['microseconds'],'gain',result['gain_pct'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--heads',type=int,choices=[16,32,64],required=True);ap.add_argument('--simulate',action='store_true')
    a=ap.parse_args();main(a.heads,a.simulate)
