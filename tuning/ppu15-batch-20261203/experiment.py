"""49-case PPU1.5 scheduling experiment using the original semantic bundles."""
import argparse
from collections import defaultdict
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(__file__).resolve().parents[1]/"source"

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(value,ensure_ascii=False,separators=(",",":")).encode()
    if path.suffix==".gz":raw=gzip.compress(raw,mtime=0)
    temp=path.with_name(path.name+".tmp")
    temp.write_bytes(raw)
    temp.replace(path)

def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)

def transform(document,mode):
    from gtsim_region_pipeline import conflicts
    doc=copy.deepcopy(document)
    edits=[]
    if mode.startswith("swizzle"):
        panel=int(mode[len("swizzle"):])
        assert panel>0
        old=doc.get("swizzle",0)
        doc["swizzle"]=panel
        edits.append(dict(kind="cta_swizzle",old=old,new=panel))
    if mode=="l2read":
        for template in doc["templates"]:
            for op in template["operations"]:
                if op.get("kind")=="memory" and op.get("access")=="read" and op.get("path")=="kvd":
                    op["path"]="l2"
                    edits.append(dict(kind="l2_read_route",template=template["id"],operation=op["id"]))
    if mode in ("async","combined","rowbatch"):
        for template in doc["templates"]:
            ops=template["operations"]
            for i,op in enumerate(ops[:-1]):
                delivery=ops[i+1]
                if (op["kind"]=="memory" and op["access"]=="read" and op["path"]=="kvd"
                    and delivery.get("port")=="TSM" and op["id"] in delivery.get("depends",[])):
                    op["path"]="l2"
                    edits.append(dict(kind="async_copy",template=template["id"],operation=op["id"]))
    if mode in ("vector","combined","rowbatch"):
        # Cross-row shuffle groups require a physical routing proof. This pass
        # batches only independent, pointwise vector chains, with disjoint views.
        allowed={"cast","add","sub","mul","div","exp","exp2","log2","abs","select","compare","bitwise","shift","fill","min","max"}
        if mode=="rowbatch":
            allowed.update(("shuffle_xor",))
        templates={t["id"]:t for t in doc["templates"]}
        for phase in doc["phases"]:
            regions=phase["regions"]
            groups=[]
            current=[]
            def eligible(r):
                t=templates[r["template"]]
                return (t["chunks"]==1 and len(t["operations"])>0
                        and all(o["kind"]=="vector" and o["op"] in allowed for o in t["operations"])
                        and (mode=="rowbatch" or not any(o.get("op") in ("min","max") for o in t["operations"])))
            def flush():
                if current:groups.append(current.copy())
                current.clear()
            for region in regions:
                if not eligible(region):
                    flush()
                    groups.append([region])
                    continue
                if current and (len(current)>=16
                    or templates[current[0]["template"]]["operations"]!=templates[region["template"]]["operations"]
                    or any(conflicts(doc,a,region,iterations=phase["iterations"]) for a in current)
                    or any(e["distance"]==0 and e["region"] in {a["id"] for a in current} for e in region["depends"])):
                    flush()
                current.append(region)
            flush()
            rename={}
            packed=[]
            for group in groups:
                first=group[0]
                if len(group)>1:
                    before=[r["id"] for r in group]
                    for op in templates[first["template"]]["operations"]:
                        op["elements"]*=len(group)
                    first["depends"]=[e for r in group for e in r["depends"]]
                    for key in ("reads","writes"):
                        first[key]=list(dict.fromkeys(v for r in group for v in r[key]))
                    for r in group[1:]:
                        rename[r["id"]]=first["id"]
                        del templates[r["template"]]
                    edits.append(dict(kind="pointwise_batch",phase=phase["id"],regions=before))
                packed.append(first)
            for r in packed:
                unique={}
                for e in r["depends"]:
                    e["region"]=rename.get(e["region"],e["region"])
                    key=tuple(e[k] for k in ("region","distance","view","lanes","event"))
                    unique[key]=e
                r["depends"]=list(unique.values())
            phase["regions"]=packed
        doc["templates"]=list(templates.values())
    if mode.startswith("window"):
        limit=int(mode[6:])
        for p in doc["phases"]:
            if p["window"]>limit:
                edits.append(dict(kind="bounded_window",phase=p["id"],old=p["window"],new=limit))
                p["window"]=limit
    return doc,edits

def run(args):
    sys.path.insert(0,str(args.out/"engine/scripts"))
    from gtsim_region_model import Profile,default_profile,Program
    from gtsim_region_tile import compile_bundle
    from gtsim_region_runtime import Simulator
    from gtsim_region_family import ProgramFamily
    from gtsim_region_parameters import describe
    folder=args.out/"cases"/args.case
    folder.mkdir(parents=True,exist_ok=True)
    historical=read(SOURCE/args.case/"report.json")
    profile=Profile(default_profile(),model="basic")
    assert describe(profile)==historical["effective_parameters"],"hardware parameters changed"
    began=time.monotonic()
    basepath=folder/"baseline.region.json.gz"
    if basepath.exists():
        base=read(basepath)
    else:
        print(args.case,"compile",flush=True)
        bundle=read(SOURCE/args.case/"bundle.json.gz")
        base=compile_bundle(bundle,profile,read(SOURCE/args.case/"tile_inputs.json"),None)
        save(basepath,base)
    edits=[]
    class OptimizedFamily(ProgramFamily):
        def compile_leaf(self,bounds):
            program=super().compile_leaf(bounds)
            original=program.document
            if args.mode=="baseline":return program
            changed,changes=transform(original,args.mode)
            edits.extend(changes)
            key="-".join(f"{a}_{b}" for a,b in bounds)
            save(folder/args.mode/(key+".region.json.gz"), changed)
            return Program(changed,profile)
    if base["schema"]=="gtsim.region.family.v1":
        from functools import lru_cache
        OptimizedFamily.compile_leaf=lru_cache(maxsize=64)(OptimizedFamily.compile_leaf)
        program=OptimizedFamily(base,profile)
        leaves=folder/"leaves"
        leaves.mkdir(exist_ok=True)
        manifest_path = SOURCE / args.case / "host_preparation_manifest.json.gz"
        if manifest_path.exists():
            manifest = read(manifest_path)
            assert manifest["document"]["inputs"] == base["inputs"]
            assert manifest["document"]["source"] == base["source"]
            def restore_tree(node):
                if "children" not in node:
                    return dict(node)
                return dict(node, children={int(k): restore_tree(v) for k,v in node["children"].items()})
            program.tree = restore_tree(manifest["tree"])
        original_compile=ProgramFamily.compile_leaf
        def cached(self,bounds):
            key="-".join(f"{a}_{b}" for a,b in bounds)
            path=leaves/(key+".json.gz")
            if path.exists():
                return Program(read(path),profile)
            p=original_compile(self,bounds)
            save(path,p.document)
            return p
        ProgramFamily.compile_leaf=cached
    else:
        doc,edits=transform(base,args.mode)
        program=Program(doc,profile)
        save(folder/(args.mode+".region.json.gz"),doc)
    if base["schema"]!="gtsim.region.family.v1":
        fingerprint=hashlib.sha256(json.dumps(program.document,sort_keys=True).encode()).hexdigest()
        for previous in folder.glob("*.result.json.gz"):
            prior=read(previous)
            if prior.get("program_sha256")==fingerprint:
                result=dict(prior,mode=args.mode,reused_identical_program=previous.name)
                save(folder/(args.mode+".result.json.gz"),result)
                save(folder/(args.mode+".audit.json"),dict(edits=edits,work=prior["work"],schema=base["schema"],grid=base["grid"]))
                print(args.case,args.mode,"identical program",previous.name,flush=True)
                return
    else:
        fingerprint=None
    print(args.case,args.mode,"summary",flush=True)
    summary=program.summary()
    save(folder/(args.mode+".audit.json"),dict(edits=edits,work=summary["work"],schema=base["schema"],grid=base["grid"]))
    intervals=defaultdict(list)
    events=0
    last=time.monotonic()
    def trace(e):
        nonlocal events,last
        events+=1
        if e["event"]=="service":
            for key in e["work_cycles"]:
                if key.startswith("private:"):continue
                intervals[key].append([e["cycle"]/1300,e["end"]/1300])
        if time.monotonic()-last>15:
            save(folder/(args.mode+".progress.json"),dict(events=events,cycle=e["cycle"],seconds=time.monotonic()-began))
            last=time.monotonic()
    print(args.case,args.mode,"simulate",summary.get("ctas"),flush=True)
    from gtsim_region_native import cache_factory, installed_library
    library = installed_library()
    timing=Simulator(program,trace=trace,trace_ctas=[0],cache_factory=cache_factory(library) if library else None).run()
    result=dict(case=args.case,mode=args.mode,microseconds=timing["microseconds"],cycles=timing["cycles"],
                historical_us=historical["microseconds"],program_sha256=fingerprint,profile_sha256=profile.sha256,
                parameters_equal=True,seconds=time.monotonic()-began,edits=len(edits),
                work=summary["work"],physical_service_cycles=summary["physical_service_cycles"],
                memory_stats=timing.get("memory_stats"),lanes=intervals,grid=base["grid"])
    save(folder/(args.mode+".result.json.gz"),result)
    print(args.case,args.mode,result["microseconds"],"seconds",result["seconds"],flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case")
    ap.add_argument("mode",choices=("baseline","async","vector","combined","rowbatch","window2","window4","swizzle1","swizzle2","swizzle4","swizzle8","l2read"))
    ap.add_argument("--out",type=Path,required=True)
    run(ap.parse_args())


