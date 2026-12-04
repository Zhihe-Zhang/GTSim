import sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(root/'tests'),str(root/'scripts')]
from region_bundle_coverage import load,seal
from gtsim_tile_bundle import validate
from gtsim_region_tile import compile_bundle
from gtsim_region_model import Profile,Program,default_profile
from gtsim_region_runtime import Simulator
b=load('indexed_loop'); ir=validate(b)[0]['semantic']
def node(kind,data):
 ir.nodes.append(dict(type=kind,data=data)); return len(ir.nodes)-1
def integer(x): return node('ir.IntImm',dict(dtype='int32',value=x,span=0))
threads={ir.data(n['data']['thread_tag']):n['data']['var'] for n in ir.nodes if n['type']=='tirx.IterVar'}
tx=threads['threadIdx.x']
index=node('tirx.FloorMod',dict(a=tx,b=integer(2),dtype='int32',span=0))
loadref=node('tirx.BufferLoad',dict(buffer=84,indices=node('ffi.Array',[index]),dtype='int32',predicate=0,span=0))
var=node('tirx.Var',dict(dtype='int32',name=node('ffi.String','gate'),type_annotation=node('ir.PrimType',dict(dtype='int32')),span=0))
bind=node('tirx.Bind',dict(var=var,value=loadref,span=0))
condition=node('tirx.GT',dict(a=var,b=integer(0),dtype='bool',span=0))
store=node('tirx.BufferStore',dict(buffer=96,indices=node('ffi.Array',[tx]),value=node('ir.FloatImm',dict(dtype='float32',value=1.0,span=0)),predicate=0,span=0))
branch=node('tirx.IfThenElse',dict(condition=condition,then_case=store,else_case=0,span=0))
ir.data(271)['body']=node('tirx.SeqStmt',dict(seq=node('ffi.Array',[bind,branch,ir.data(271)['body']]),span=0))
doc=compile_bundle(seal(b),Profile(default_profile()),{'I':[1,0]})
print('PHASES',json.dumps(doc['phases']))
trace=[]
result=Simulator(Program(doc,Profile(default_profile())),trace=trace.append).run()
print('WORK',result['accounting']['work'])
print('EVENTS',json.dumps([e for e in trace if e['event'] in ('ready','complete')]))
output = root / 'build' / 'issue15-repro' / (Path(__file__).stem + '.json')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(dict(document=doc,result=result,trace=trace),indent=2))
