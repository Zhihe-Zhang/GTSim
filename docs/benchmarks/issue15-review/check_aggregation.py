import copy, json, random, sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(root/'tests'),str(root/'scripts')]
from region_aggregate import chain_document,dependency
from gtsim_region_aggregate import aggregate_register_chains
from gtsim_region_model import Profile,Program,default_profile
from gtsim_region_runtime import Simulator
p=Profile(default_profile()); rng=random.Random(11202); cases=[]
for trial in range(48):
 n=rng.randrange(2,24); d=chain_document(n,elements=rng.choice([1,31,128,129,256,1025]))
 d['grid']=[rng.choice([1,4,40]),1,1]
 regions=d['phases'][0]['regions']
 # Observe arbitrary chain boundaries on a different resource.
 for j,cut in enumerate(sorted(rng.sample(range(n),rng.randrange(min(4,n))))):
  name='observer'+str(j); view='observer_view'+str(j)
  d['views'][view]=dict(d['views']['x'],offset=40000+j*128,shape=[16])
  d['templates'].append(dict(id=name,view=view,chunks=1,execution='dag',evidence='review',operations=[dict(id='exp',kind='vector',op='exp',dtype='float32',elements=rng.randrange(1,300))]))
  regions.append(dict(id=name,template=name,reads=['y'],writes=[view],depends=[dependency('step'+str(cut))]))
 # Observers logically read latest state; add appropriate write-after-read edges
 # instead of manufacturing a race. This also exercises rejected folding.
 for r in regions[n:]:
  cut=int(r['depends'][0]['region'][4:])
  if cut+1<n: regions[cut+1]['depends'].append(dependency(r['id']))
 # Put consumers before the next write in declaration order.
 regions[:]=sorted(regions,key=lambda r: (int(r['id'][4:])*2 if r['id'].startswith('step') else int(r['depends'][0]['region'][4:])*2+1))
 a=copy.deepcopy(d); aggregate_register_chains(a,p)
 results=[]
 for raw in (d,a):
  trace=[]; result=Simulator(Program(raw,p),trace=trace.append).run()
  visible={(e['cta'],e['region']):e['cycle'] for e in trace if e['event']=='complete' and e['region'].startswith('observer')}
  results.append((result,visible))
 x,y=results
 assert abs(x[0]['cycles']-y[0]['cycles'])<1e-6,(trial,x[0]['cycles'],y[0]['cycles'])
 assert x[0]['accounting']['work']==y[0]['accounting']['work']
 assert x[0]['physical_service_cycles']==y[0]['physical_service_cycles']
 assert x[1].keys()==y[1].keys()
 assert all(abs(x[1][k]-y[1][k])<1e-6 for k in x[1])
 cases.append(dict(trial=trial,ctas=d['grid'][0],before=len(regions),after=len(a['phases'][0]['regions']),cycles=x[0]['cycles']))
print('PASS',len(cases),'aggregation differential cases')
output = root / 'build' / 'issue15-repro' / (Path(__file__).stem + '.json')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(cases,indent=2))
