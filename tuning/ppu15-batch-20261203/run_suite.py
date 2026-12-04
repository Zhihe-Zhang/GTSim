"""Run per-case baseline and two candidate schedules with bounded host parallelism."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from experiment import read,save,ROOT

def one(case,args):
    records=[]
    for mode in args.modes:
        folder=args.out/"cases"/case
        log=args.out/"logs"/f"{case}-{mode}.log"
        error=log.with_suffix(".err")
        final=folder/(mode+".result.json.gz")
        if final.exists():
            records.append(dict(mode=mode,status="complete",seconds=read(final)["seconds"]))
            continue
        command=[sys.executable,"-X","utf8",str(Path(__file__).with_name("experiment.py")),case,mode,"--out",str(args.out)]
        start=time.monotonic()
        with log.open("w",encoding="utf8") as stream,error.open("w",encoding="utf8") as err:
            try:
                result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=err,timeout=args.timeout,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"))
                status="complete" if result.returncode==0 and final.exists() else "failed"
            except subprocess.TimeoutExpired:
                status="timeout"
        records.append(dict(mode=mode,status=status,seconds=time.monotonic()-start))
        save(folder/"status.json",records)
        print(case,mode,status,flush=True)
        if status!="complete":break
    return case,records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",nargs="+",default=["baseline","combined","window2"])
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--timeout",type=int,default=2400)
    p.add_argument("--exclude",nargs="*",default=[])
    p.add_argument("--cases",nargs="*")
    a=p.parse_args()
    names=[c["name"] for c in read(a.out/"baseline.json")["cases"] if c["name"] not in a.exclude]
    if a.cases:names=[n for n in names if n in a.cases]
    a.out.joinpath("logs").mkdir(exist_ok=True)
    report={}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(one,n,a) for n in names]):
            name,result=future.result()
            report[name]=result
            save(a.out/"suite-status.json",report)

