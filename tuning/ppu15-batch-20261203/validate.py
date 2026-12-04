"""Check every transformed document against its original operation and dependency domain."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys
from experiment import read,save,transform,SOURCE

def check(base,candidate,mode):
    if mode.startswith("swizzle"):
        from gtsim_templates import coordinates
        panel=int(mode[len("swizzle"):])
        assert candidate["swizzle"]==panel
        restored=copy.deepcopy(candidate)
        restored["swizzle"]=base["swizzle"]
        assert restored==base
        grid=base["grid"]
        count=grid[0]*grid[1]*grid[2]
        assert {coordinates(i,grid,panel) for i in range(count)}=={coordinates(i,grid,base["swizzle"]) for i in range(count)}
        return dict(proof="CTA coordinate bijection; all regions, memory addresses and work unchanged",groups=0)
    if mode.startswith("window"):
        restored=copy.deepcopy(candidate)
        for left,right in zip(base["phases"],restored["phases"]):
            assert right["window"]<=left["window"]
            right["window"]=left["window"]
        assert restored==base
        return dict(proof="bounded scheduling window",groups=0)
    before={t["id"]:t for t in base["templates"]}
    after={t["id"]:t for t in candidate["templates"]}
    oldregions={r["id"]:r for p in base["phases"] for r in p["regions"]}
    _,edits=transform(base,mode)
    groups=[e["regions"] for e in edits if e["kind"]=="pointwise_batch"]
    names={}
    merged_members={}
    for members in groups:
        for name in members:
            assert name not in names
            names[name]=members[0]
        merged_members[members[0]]=members
    op_count=0
    for phase in candidate["phases"]:
        for region in phase["regions"]:
            members=merged_members.get(region["id"],[region["id"]])
            old=[oldregions[n] for n in members]
            for key in ("reads","writes"):
                assert set(region[key])=={v for r in old for v in r[key]}
            expected_edges=set()
            for r in old:
                for edge in r["depends"]:
                    e=dict(edge,region=names.get(edge["region"],edge["region"]))
                    expected_edges.add(tuple(sorted(e.items())))
            assert {tuple(sorted(e.items())) for e in region["depends"]}==expected_edges
            target=after[region["template"]]
            original=before[old[0]["template"]]
            restored=copy.deepcopy(target)
            assert len(restored["operations"])==len(original["operations"])
            for op,source in zip(restored["operations"],original["operations"]):
                if len(members)>1:
                    assert op["kind"]=="vector"
                    assert op["elements"]==source["elements"]*len(members)
                    op["elements"]=source["elements"]
                if op.get("kind")=="memory":
                    assert op.get("path")==source.get("path") or (source["access"]=="read" and source["path"]=="kvd" and op["path"]=="l2")
                    op["path"]=source["path"]
                assert op==source
                op_count+=len(members)
            for r in old:
                assert before[r["template"]]["operations"]==original["operations"]
    # Buffers, virtual ranges, launch geometry and capacity budgets are exact.
    for key in base:
        if key not in ("phases","templates"):
            assert candidate[key]==base[key],key
    assert {t["id"] for t in candidate["templates"]}==set(before)-{oldregions[m]["template"] for g in groups for m in g[1:]}
    return dict(proof="identical operator chains on independent buffer domains, conservative predecessor union",
                groups=len(groups),expanded_operations=op_count,async_copies=sum(e["kind"]=="async_copy" for e in edits))

def validate_folder(item):
    out, folder = item
    sys.path.insert(0,str(out/"engine/scripts"))
    basepath=folder/"baseline.region.json.gz"
    if not basepath.exists():return folder.name, {}
    document=read(basepath)
    baselines=list(folder.glob("baseline.result.json.gz"))
    if not baselines:return folder.name, {}
    if baselines:
        rerun=read(baselines[0])
        assert abs(rerun["microseconds"]-rerun["historical_us"])<=max(1e-8,rerun["historical_us"]*1e-9),folder.name
    cases={}
    paths=list(folder.glob("*.result.json.gz"))
    extra=read(out/"supplementary-validation.json").get(folder.name,{}) if (out/"supplementary-validation.json").exists() else {}
    for path in paths:
        mode=path.name.split(".")[0]
        if mode=="baseline":continue
        if mode in extra:
            # These transforms have their own semantic/domain witnesses.
            # candidate_checks validates their frozen DSL and receipt hashes.
            continue
        if mode=="l2read":
            cases[mode]=dict(passed=False,eligible=False,reason="non-staging direct-register L2 route lacks physical path proof")
            continue
        if mode=="rowbatch":
            if document["schema"]=="gtsim.region.family.v1":
                cases[mode]=dict(passed=False,eligible=False,reason="family row batching requires per-leaf physical subgroup proof")
                continue
            templates={t["id"]:t for t in document["templates"]}
            regions={r["id"]:r for phase in document["phases"] for r in phase["regions"]}
            _, edits=transform(document,mode)
            unsafe=any(
                op.get("op") in ("shuffle_xor","min","max")
                for edit in edits if edit["kind"]=="pointwise_batch"
                for op in templates[regions[edit["regions"][0]]["template"]]["operations"]
            )
            if unsafe:
                cases[mode]=dict(passed=False,eligible=False,reason="shuffle/reduction subgroup mapping requires independent proof")
                continue
        details=[]
        missing_saved=0
        docs=list((folder/"leaves").glob("*.json.gz")) if document["schema"]=="gtsim.region.family.v1" else [basepath]
        for original in docs:
            base=read(original)
            changed,_=transform(base,mode)
            if document["schema"] == "gtsim.region.family.v1":
                candidate_path = folder/mode/(original.name.replace(".json.gz", ".region.json.gz"))
                if candidate_path.exists():
                    assert read(candidate_path) == changed, (folder.name, mode, "family leaf differs", original.name)
                else:
                    missing_saved += 1
            details.append(check(base,changed,mode))
        result=read(path)
        if document["schema"] != "gtsim.region.family.v1":
            saved = read(folder/(mode+".region.json.gz"))
            expected, _ = transform(document, mode)
            assert saved == expected, (folder.name, mode, "saved candidate differs")
            digest = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
            if result.get("program_sha256") is not None:
                assert digest == result["program_sha256"], (folder.name, mode, "fingerprint")
        baseline=read(folder/"baseline.result.json.gz")
        for key,value in baseline["work"].items():
            if key!="executed_elements":
                assert abs(value-result["work"].get(key,0))<max(1e-7,abs(value)*1e-12),(folder.name,mode,key)
        assert result["work"].get("executed_elements",0)<=baseline["work"].get("executed_elements",0)+1e-7
        cases[mode]=dict(passed=True,eligible=missing_saved == 0 and (document["schema"] == "gtsim.region.family.v1" or bool(result.get("program_sha256"))),domains=len(details),missing_saved=missing_saved,details=details,
                         reason="missing saved candidate leaves" if missing_saved else "saved DSL, operations, domains, dependencies and work checked")
    return folder.name, cases


def main(out):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    folders=sorted(x for x in (out/"cases").iterdir() if x.is_dir())
    report={}
    with ProcessPoolExecutor(max_workers=7) as pool:
        futures=[pool.submit(validate_folder,(out,folder)) for folder in folders]
        for future in as_completed(futures):
            name,cases=future.result()
            report[name]=cases
            save(out/"validation-progress.json",dict(case=name,completed=len(report)))
    save(out/"validation.json",report)
    print("audited",sum(len(v) for v in report.values()),"candidate runs across",len(report),"cases")

if __name__=="__main__":main(Path(sys.argv[1]))

