import sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(root/'tests'),str(root/'scripts')]
from region_bundle_coverage import load,seal
from gtsim_tile_bundle import validate
from gtsim_region_tile import compile_bundle
from gtsim_region_model import Profile,Program,default_profile
out={}
for name in ('bound_parallel','bound_inline'):
 b=load(name); ir=validate(b)[0]['semantic']
 tx=next(n['data']['var'] for n in ir.nodes if n['type']=='tirx.IterVar' and ir.data(n['data']['thread_tag'])=='threadIdx.x')
 changed=0
 for n in ir.nodes:
  if n['type']=='tirx.BufferLoad':
   ix=ir.data(n['data']['indices'])
   if len(ix)==2 and ir.kind(ix[1])!='ir.IntImm':
    ix[1]=tx; changed+=1
 try:
  doc=compile_bundle(seal(b),Profile(default_profile()))
  p=Program(doc,Profile(default_profile()))
  out[name]=dict(changed=changed,status='accepted',work=p.summary()['work'],phases=doc['phases'])
 except ValueError as e: out[name]=dict(changed=changed,status='rejected',reason=str(e))
print(json.dumps({k:{x:y for x,y in v.items() if x!='phases'} for k,v in out.items()},indent=2))
output = root / 'build' / 'issue15-repro' / (Path(__file__).stem + '.json')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(out,indent=2))
