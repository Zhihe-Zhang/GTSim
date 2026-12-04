#!/usr/bin/env python3
"""Bundle region reports and JSONL service traces into one offline HTML file."""

import argparse
import json
from pathlib import Path

PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>PPU 区域模型验收与流水</title>
<style>
body{font:15px system-ui;margin:24px;background:#f5f7fb;color:#18293d}h1{font-size:24px}
section{background:white;border:1px solid #dbe2eb;border-radius:10px;padding:18px;margin:16px 0}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}
select,input{padding:7px;margin:5px}pre{white-space:pre-wrap;word-break:break-all;font-size:12px}
.note{color:#53657c;line-height:1.6}canvas{width:100%;display:block}#tip{min-height:3em;white-space:pre-wrap}
button{padding:7px 12px}summary{cursor:pointer}#plot{overflow:auto;max-height:700px}
</style><h1>PPU 1.5 区域模型 · 验收与流水</h1>
<p class="note">所有报告和图数据均嵌入此 HTML，可离线分享。横轴为模型周期；色条表示共享资源服务。
灰线是区域就绪至完成的跨度，包含等待。它不是 warp / PASM 指令流水，也不是实卡测量。</p>
<section><h2>用例</h2><select id="run"></select><div id="metrics"></div>
<label>CTA <select id="cta"></select></label><label>迭代 <select id="iteration"></select></label>
<label>时间放大 <input id="zoom" type="range" min="1" max="20" value="1"></label>
<div id="legend" class="note"></div><div id="plot"><canvas id="canvas"></canvas></div><pre id="tip"></pre>
<details><summary>完整报告、参数来源与限制</summary><pre id="report"></pre></details></section>
<section><h2>自动覆盖与回退</h2><div id="coverage"></div>
<details><summary>完整验收数据</summary><pre id="audit"></pre></details></section>
<script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id), runs=data.runs;
const colors=['#397eb8','#cb8b26','#3d9b75','#9463be','#d86769','#4da5b4','#7b8750'];
let hit=[];
function options(id,values){$(id).replaceChildren(...values.map(([v,t])=>{let o=document.createElement('option');o.value=v;o.textContent=t;return o}));}
function selectRun(){let r=runs[+$('run').value];$('report').textContent=JSON.stringify({report:r.report,region_program:r.region_program??null},null,2);
let p=r.report;$('metrics').textContent=`${p.status} · ${p.accounting?.ctas??'?'} CTA · ${p.cycles?.toFixed(3)??'—'} cycles · ${p.microseconds?.toFixed(3)??'—'} μs · ${p.accounting?.templates??'?'} templates`;
options('cta',[...new Set(r.events.map(e=>e.cta))].sort((a,b)=>a-b).map(n=>[n,n]));selectCTA();}
function selectCTA(){let es=runs[+$('run').value].events.filter(e=>e.cta===+$('cta').value);
options('iteration',[['all','全部'],...[...new Set(es.map(e=>e.iteration).filter(n=>n!==undefined))].sort((a,b)=>a-b).map(n=>[n,n])]);draw();}
function draw(){let run=runs[+$('run').value],es=run.events.filter(e=>e.cta===+$('cta').value&&($('iteration').value==='all'||e.iteration===+$('iteration').value));
let rows=new Map();for(let e of es){let k=[e.phase,e.iteration,e.lane,e.region].join('/');if(!rows.has(k))rows.set(k,{key:k,start:Infinity,end:0,services:[]});let r=rows.get(k);r.start=Math.min(r.start,e.cycle);r.end=Math.max(r.end,e.end??e.cycle);if(e.event==='service')r.services.push(e);}
let list=[...rows.values()].sort((a,b)=>a.start-b.start||a.key.localeCompare(b.key));
let ports=[...new Set(es.filter(e=>e.event==='service').flatMap(e=>Object.keys(e.work_cycles).filter(k=>!k.startsWith('private'))))].sort();
$('legend').textContent=ports.map((p,i)=>`${i+1}: ${p}`).join(' · ');
let cv=$('canvas'),width=Math.max(900,$('plot').clientWidth)*+$('zoom').value,height=Math.max(90,list.length*26+45);
cv.width=width;cv.height=height;cv.style.width=width+'px';cv.style.height=height+'px';let ctx=cv.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,width,height);ctx.font='12px system-ui';hit=[];
if(!list.length){ctx.fillStyle='#53657c';ctx.fillText('没有选定范围的服务 trace。',15,30);return}
let lo=Math.min(...list.map(r=>r.start)),hi=Math.max(...list.map(r=>r.end)),scale=(width-260)/Math.max(hi-lo,1),x=t=>220+(t-lo)*scale;
ctx.fillStyle='#18293d';ctx.fillText(`${lo.toFixed(2)} cycles`,220,16);ctx.fillText(`${hi.toFixed(2)} cycles`,width-150,16);
list.forEach((r,i)=>{let y=32+i*26;ctx.fillStyle='#53657c';ctx.fillText('p/iter/lane/region '+r.key,5,y+12);ctx.fillStyle='#d7dee8';ctx.fillRect(x(r.start),y+6,Math.max(1,(r.end-r.start)*scale),4);
for(let e of r.services){let resources=Object.keys(e.work_cycles).filter(k=>!k.startsWith('private'));let port=resources[0]??'private';ctx.fillStyle=colors[Math.max(0,ports.indexOf(port))%colors.length];ctx.fillRect(x(e.cycle),y,Math.max(1,(e.end-e.cycle)*scale),16);hit.push({x:x(e.cycle),right:x(e.end),y,event:e});}});
}
$('canvas').onmousemove=e=>{let rect=e.target.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;let h=hit.find(h=>x>=h.x&&x<=Math.max(h.right,h.x+1)&&y>=h.y&&y<=h.y+16);$('tip').textContent=h?JSON.stringify(h.event,null,2):'指向色条可查看资源服务量、区域、view 与时间。';};
options('run',runs.map((r,i)=>[i,r.label]));$('run').onchange=selectRun;$('cta').onchange=selectCTA;$('iteration').onchange=draw;$('zoom').oninput=draw;
let audit=data.audit;$('audit').textContent=JSON.stringify(audit,null,2);if(audit){let p=document.createElement('p');p.textContent=`共 ${audit.total} 项：支持 ${audit.supported}，回退 ${audit.unsupported}；实卡精度未校准。`;$('coverage').append(p);let table=document.createElement('table');for(let item of audit.results){let tr=document.createElement('tr');for(let text of [item.id,item.region.status,item.region.fallback_reason??(item.region_vs_fine_percent!==undefined?`相对细粒度 ${item.region_vs_fine_percent.toFixed(2)}%`:'')]){let td=document.createElement('td');td.textContent=text;tr.append(td)}table.append(tr)}$('coverage').append(table)}else $('coverage').textContent='未附覆盖率报告。';
if(runs.length)selectRun();window.onresize=draw;
</script></html>"""


def render(runs, audit=None):
    payload = json.dumps(dict(runs=runs, audit=audit), ensure_ascii=False, separators=(",", ":"))
    return PAGE.replace("__DATA__", payload.replace("<", "\\u003c").replace("&", "\\u0026"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("LABEL", "REPORT", "TRACE"),
        required=True,
        help="repeat for each run; TRACE '-' means no trace",
    )
    parser.add_argument("--audit", type=Path)
    parser.add_argument(
        "--program",
        action="append",
        nargs=2,
        default=[],
        metavar=("LABEL", "REGION_JSON"),
        help="embed the emitted region program for this run label",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = [Path(p).resolve() for _, report, trace in args.run for p in (report, trace) if p != "-"]
    if args.audit:
        sources.append(args.audit.resolve())
    sources.extend(Path(path).resolve() for _, path in args.program)
    programs = dict(args.program)
    if len(programs) != len(args.program) or not programs.keys() <= {label for label, _, _ in args.run}:
        parser.error("program labels must be unique and match --run labels")
    if args.output.resolve() in sources:
        parser.error("output must not overwrite source data")
    runs = []
    for label, report, trace in args.run:
        events = []
        if trace != "-":
            with Path(trace).open(encoding="utf-8") as source:
                events = [json.loads(line) for line in source if line.strip()]
        runs.append(
            dict(
                label=label,
                report=json.loads(Path(report).read_text(encoding="utf-8")),
                events=events,
                region_program=(
                    json.loads(Path(programs[label]).read_text(encoding="utf-8"))
                    if label in programs
                    else None
                ),
            )
        )
    audit = json.loads(args.audit.read_text(encoding="utf-8")) if args.audit else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(runs, audit), encoding="utf-8")


if __name__ == "__main__":
    main()
