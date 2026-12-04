"""Freeze the requested page, 49 source bundles, and the original tile engine."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]
REVISION="9bc05088c72f557938bdbb8edd631d365c1d980e"

def prepare(out,page):
    out.mkdir(parents=True,exist_ok=True)
    source=page.read_bytes()
    text=source.decode("utf8")
    data=json.JSONDecoder().raw_decode(text.split("const DATA=",1)[1])[0]
    assert len(data["cases"])==49
    (out/"baseline.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    shutil.copy2(page,out/"原始耗时对照.html")
    entries=subprocess.check_output(["git","ls-tree","-r",REVISION,"--","scripts","configs/ppu15"],cwd=ROOT,text=True).splitlines()
    hashes={}
    for entry in entries:
        meta,name=entry.split(chr(9))
        raw=subprocess.check_output(["git","cat-file","blob",meta.split()[2]],cwd=ROOT)
        path=out/"engine"/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
        hashes[name]=hashlib.sha256(raw).hexdigest()
    originals=ROOT/"result/DeepSeek-V4.1-PPU15-tile-data"
    for c in data["cases"]:
        name=c["name"]
        case=json.loads((originals/name/"case.json").read_bytes())
        for key in ("name","family","shapes","options","source_symbol"):
            assert c[key]==case[key],(name,key)
        report=json.loads((originals/name/"report.json").read_bytes())
        assert c["ppu15_us"]==report["microseconds"]
        destination=out/"source"/name
        destination.mkdir(parents=True,exist_ok=True)
        for filename in ("bundle.json.gz","case.json","tile_inputs.json","report.json","trace.compact.json.gz"):
            shutil.copy2(originals/name/filename,destination/filename)
    code=out/"code"
    code.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob("*.py"):
        shutil.copy2(p,code/p.name)
    provenance=dict(repository=str(ROOT),base_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                    engine_commit=REVISION,engine_files_sha256=hashes,baseline_page_sha256=hashlib.sha256(source).hexdigest(),
                    count=49,cache_start="cold",scope="full grid, CTA 0 service intervals")
    (out/"provenance.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--page",type=Path,required=True)
    a=p.parse_args()
    prepare(a.out,a.page)
