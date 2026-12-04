"""Audit physical per-thread copy composition; no inferred cross-lane permutation."""
import copy,gzip,hashlib,json,math,sys
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(OUT/'engine/scripts'))
from gtsim_tilelang import TIR,Block,dtype_shape,ELEMENT_BITS

def read(p):return json.loads(gzip.decompress(p.read_bytes()))
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 data=json.dumps(d,ensure_ascii=False,separators=(',',':')).encode()
 p.write_bytes(gzip.compress(data,mtime=0) if p.suffix=='.gz' else data)

def collect(ir):
 copies=[]; vars={}; aliases={}
 def visit(ref,origin=None,loops=(),guards=()):
  kind=ir.kind(ref);d=ir.data(ref)
  if kind=='tirx.SeqStmt':
   for r in ir.data(d['seq']):visit(r,origin,loops,guards)
  elif kind=='tirx.AttrStmt':
   key=ir.data(d['attr_key'])
   if key=='thread_extent':
    it=ir.data(d['node']);vars[ir.data(it['thread_tag'])]=it['var']
   elif key=='gtsim.origin':origin=ir.scalar(d['node'],{})
   visit(d['body'],origin,loops,guards)
  elif kind=='tirx.For':visit(d['body'],origin,loops+(d,),guards)
  elif kind=='tirx.IfThenElse':
   visit(d['then_case'],origin,loops,guards+((d['condition'],True),))
   if d['else_case']:visit(d['else_case'],origin,loops,guards+((d['condition'],False),))
  elif kind=='tirx.Bind':
   if ir.kind(d['value'])=='tirx.Call':
    op,args=ir.call(d['value'])
    if op=='tirx.handle_add_byte_offset':aliases[d['var']]=(args[0],ir.scalar(args[1],{}))
  elif kind=='tirx.BufferStore' and ir.kind(d['value'])=='tirx.BufferLoad':
   copies.append(dict(ref=ref,origin=origin,store=d,load=ir.data(d['value']),loops=loops,guards=guards))
  elif 'body' in d:visit(d['body'],origin,loops,guards)
 visit(ir.body)
 return copies,vars,aliases

def run(name):
 folder=OUT/'cases'/name/'exploratory';bundle=read(OUT/'source'/name/'bundle.json.gz')
 document=bundle['artifacts']['device']['ir'];ir=TIR(document,json.loads((OUT/'source'/name/'tile_inputs.json').read_text()))
 copies,variables,aliases=collect(ir)
 block=Block(ir,0,{},math.ceil(math.prod(ir.launch.get('threadIdx.'+a,1) for a in 'xyz')/32),[])
 block.thread_vars={tag[-1]:v for tag,v in variables.items() if tag.startswith('threadIdx.')}
 def scope(buf):return block.scope(ir.data(buf)['data'])
 def access(d,env):
  ptr,dtype,starts,width=block.vector(d,env)
  offset=0
  while ptr in aliases:
   ptr,extra=aliases[ptr];offset+=extra
  assert ELEMENT_BITS[dtype]%8==0,'sub-byte copy needs bit-level proof'
  return ptr,dtype,tuple(x*(ELEMENT_BITS[dtype]//8)+offset for x in starts),width
 pairs=[]
 for a,b in zip(copies,copies[1:]):
  sa,da=scope(a['load']['buffer']),scope(a['store']['buffer'])
  sb,db=scope(b['load']['buffer']),scope(b['store']['buffer'])
  if sa=='global' and da.startswith('shared') and sb.startswith('shared') and db=='local':pairs.append(('read',a,b))
  if sa=='local' and da.startswith('shared') and sb.startswith('shared') and db=='global':pairs.append(('write',a,b))
 result=dict(case=name,bundle_sha256=bundle['bundle_sha256'],physical_sha256=bundle['artifacts']['device']['sha256'],pairs=[],eligible=False)
 for direction,a,b in pairs:
  proof=dict(direction=direction,origins=[a['origin'],b['origin']],store_nodes=[a['ref'],b['ref']],same_thread=True,checked_vectors=0,failures=[])
  if a['loops'] or b['loops']:
   proof['failures'].append('copy inside loop needs loop correspondence');result['pairs'].append(proof);continue
  digest=hashlib.sha256();witness=[]
  for z in range(ir.launch.get('blockIdx.z',1)):
   for y in range(ir.launch.get('blockIdx.y',1)):
    for x in range(ir.launch.get('blockIdx.x',1)):
     env={v:dict(zip(['blockIdx.x','blockIdx.y','blockIdx.z'],[x,y,z])).get(tag,0) for tag,v in variables.items()}
     for tid in range(math.prod(block.thread_shape)):
      lane=tid%32;e={**ir.bindings,**env,'warp_start':tid-lane,'active':(lane,),'lane':lane,**block.thread_values(tid)}
      mask_a=all(bool(ir.scalar(g,e))==truth for g,truth in a['guards'])
      mask_b=all(bool(ir.scalar(g,e))==truth for g,truth in b['guards'])
      if mask_a!=mask_b:proof['failures'].append('producer/consumer active thread masks differ');break
      if not mask_a:continue
      am=access(a['store'],e);bm=access(b['load'],e)
      if am!=bm:proof['failures'].append('shared byte positions differ between same-thread producer and consumer');break
      src=access(a['load'],e);dst=access(b['store'],e)
      if src[1]!=dst[1] or src[3]!=dst[3]:proof['failures'].append('dtype or vector width changed');break
      item=[x,y,z,tid,src,dst,am];digest.update(json.dumps(item).encode());proof['checked_vectors']+=1
      if len(witness)<8:witness.append(item)
     if proof['failures']:break
    if proof['failures']:break
   if proof['failures']:break
  proof['passed']=not proof['failures'];proof['mapping_sha256']=digest.hexdigest();proof['mapping_samples']=witness
  # The candidate device IR is a witness with the same local fragment assignment.
  # It is not claimed to be compiler/codegen validated.
  if proof['passed']:
   candidate=copy.deepcopy(document)
   if direction=='read':candidate['nodes'][b['ref']]['data']['value']=a['store']['value']
   else:candidate['nodes'][b['ref']]['data']['value']=a['store']['value']
   # Remove only the first pure copy statement, retaining barriers and all arithmetic.
   empty={'type':'tirx.SeqStmt','data':{'span':0,'seq':len(candidate['nodes'])}}
   candidate['nodes'].append({'type':'ffi.Array','data':[]});candidate['nodes'][a['ref']]=empty
   write(folder/f'quant-proof-{direction}.device.json.gz',candidate)
  result['pairs'].append(proof)
 result['limitations']=['Per-thread address composition and accepted device IR do not constitute machine-code execution or measured chip speedup.']
 finalize(name,result,document,copies,block,aliases)
 write(folder/'quant-proof-audit.json',result)
 print(name,[(x['direction'],x.get('passed'),x['checked_vectors'],x['failures']) for x in result['pairs']],flush=True)
 return result

def finalize(name,result,document,copies,block,aliases):
 from gtsim_region_tir import compile_tir
 from gtsim_region_model import Profile,default_profile,Program
 sys.path.insert(0,str(OUT/'code/upstream/tuning_tile_1203/ppu15-direct-copy'))
 from direct_copy import fuse
 folder=OUT/'cases'/name;pr=Profile(default_profile(),model='basic')
 nodes=document['nodes']
 # Require every shared load/store in this kernel to be one of the pure-copy
 # endpoints. This excludes hidden shared consumers and reduction scratch.
 copy_accesses={id(c['store']) for c in copies}|{id(c['load']) for c in copies}
 shared_other=[]
 for i,n in enumerate(nodes):
  if n['type'] not in ('tirx.BufferLoad','tirx.BufferStore'):continue
  d=n['data'];ptr=nodes[d['buffer']]['data']['data']
  if block.scope(ptr).startswith('shared') and id(d) not in copy_accesses:shared_other.append(i)
 result['shared_noncopy_accesses']=shared_other
 allowed_calls={'tirx.handle_add_byte_offset','tirx.ptx_commit_group','tirx.ptx_wait_group','tirx.tvm_storage_sync','tl.abs2','tl.max2','tirx.call_extern','tl.clamp','tirx.reinterpret','tirx.shift_right','tirx.bitwise_and','tirx.if_then_else','tirx.shift_left','tirx.bitwise_or'}
 ir=block.ir
 unknown_calls=[ir.call(i)[0] for i,n in enumerate(nodes) if n['type']=='tirx.Call' and ir.call(i)[0] not in allowed_calls]
 result['unreviewed_calls']=unknown_calls
 def normalize(d):
  d=copy.deepcopy(d)
  for i,n in enumerate(d['nodes']):
   if n['type']=='tirx.AttrStmt' and d['nodes'][n['data']['attr_key']].get('data')=='gtsim.origin':d['nodes'][i]=copy.deepcopy(d['nodes'][n['data']['body']])
  return d
 before=Program(compile_tir(normalize(document),pr,{}),pr).summary()['work']
 base=read(folder/'baseline.region.json.gz');base_work=read(folder/'baseline.result.json.gz')['work']
 origins=base.get('analysis',{}).get('region_origins',{})
 modes={}
 for mode,sides in [('direct-read',['read']),('direct-write',['write']),('direct-both',['read','write'])]:
  path=folder/'exploratory'/(mode+'.region.json.gz')
  if not path.exists():continue
  selected=[p for p in result['pairs'] if p['direction'] in sides]
  if len(selected)!=len(sides) or not all(p.get('passed') for p in selected):continue
  candidate=copy.deepcopy(document);dsl=copy.deepcopy(base);origin_check=[]
  for side in sides:
   pair=next(p for p in selected if p['direction']==side);a,b=pair['store_nodes']
   candidate['nodes'][b]['data']['value']=document['nodes'][a]['data']['value']
   candidate['nodes'][a]={'type':'tirx.SeqStmt','data':{'span':0,'seq':len(candidate['nodes'])}}
   candidate['nodes'].append({'type':'ffi.Array','data':[]})
   before_regions={r['id'] for phase in dsl['phases'] for r in phase['regions']}
   assert fuse(dsl,side)
   after_regions={r['id'] for phase in dsl['phases'] for r in phase['regions']}
   removed=before_regions-after_regions;assert len(removed)==1
   deleted=removed.pop(); assert origins[deleted]==pair['origins'][0],(deleted,pair)
   # Exactly one surviving source-origin copy represents the new direct transfer.
   surviving=[r for phase in dsl['phases'] for r in phase['regions'] if origins[r['id']]==pair['origins'][1]]
   assert len(surviving)==1
   origin_check.append([side,deleted,surviving[0]['id'],pair['origins']])
  assert dsl==read(path),'saved exploratory DSL differs from audited fusion'
  clean=normalize(candidate);after=Program(compile_tir(clean,pr,{}),pr).summary()['work']
  assert {k:v for k,v in before.items() if 'TSM' not in k}=={k:v for k,v in after.items() if 'TSM' not in k}
  result_work=read(folder/'exploratory'/(mode+'.result.json.gz'))['work']
  assert before.get('bytes:TSM',0)-after.get('bytes:TSM',0)==base_work.get('bytes:TSM',0)-result_work.get('bytes:TSM',0),'physical and semantic TSM savings differ'
  dst=folder/'exploratory'/('quant-proof-'+mode+'.device.json.gz');write(dst,clean)
  proof=dict(passed=not(shared_other or unknown_calls),eligible=not(shared_other or unknown_calls),proof='all-CTA per-thread same-byte vector composition, source-origin correspondence, no other shared accesses, accepted device IR; arithmetic and all non-TSM work unchanged',origin_correspondence=origin_check,tsm_bytes_removed=before.get('bytes:TSM',0)-after.get('bytes:TSM',0),program_sha256=hashlib.sha256(json.dumps(dsl,sort_keys=True).encode()).hexdigest(),device_ir_sha256=hashlib.sha256(json.dumps(clean,sort_keys=True).encode()).hexdigest(),machine_code_tested=False)
  modes[mode]=proof
  receipt=read(folder/'exploratory'/(mode+'.result.json.gz'))
  receipt.update(program_sha256=proof['program_sha256'],mode='quant-proof-'+mode,validation=proof,semantic_validation='physical device IR and per-thread bit-preserving copy composition',machine_code_tested=False)
  write(folder/'exploratory'/('quant-proof-'+mode+'.region.json.gz'),dsl)
  write(folder/'exploratory'/('quant-proof-'+mode+'.result.json.gz'),receipt)
 result['modes']=modes;result['eligible']=bool(modes) and all(v['eligible'] for v in modes.values())

if __name__=='__main__':
 for name in sys.argv[1:]:run(name)
