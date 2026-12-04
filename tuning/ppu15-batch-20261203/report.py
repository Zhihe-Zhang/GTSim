"""Render before/after CTA resource traces and a standalone 49-case HTML report."""
from collections import defaultdict
from datetime import datetime
import html
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

from PIL import Image,ImageDraw,ImageFont
from experiment import read,save,ROOT
from candidate_checks import load_validations

NAMES={"HBM":"HBM","LLC":"LLC","RETURN":"NoC / RETURN","L2":"CE L2","L2_WRITE":"CE L2 write","KVD":"CU KVD","TSM":"CU TSM","CUBE":"Cube","SIMD":"SIMD","SFU":"SFU","SHFL":"SHFL","ATOMIC":"Atomic"}
PALETTE=["#237e75","#3f74ac","#c3832c","#87639d","#bb5b69","#597a39"]
FONT="C:/Windows/Fonts/msyh.ttc"
BOLD="C:/Windows/Fonts/msyhbd.ttc"

def font(size,bold=False):
    return ImageFont.truetype(BOLD if bold else FONT,size)

def merged(lanes):
    result=defaultdict(list)
    for name,arr in lanes.items():
        result[name.split(":")[-1]].extend(arr)
    for name,arr in result.items():
        joined=[]
        for start,end in sorted(arr):
            if joined and start<=joined[-1][1]+1e-9:
                joined[-1][1]=max(joined[-1][1],end)
            else:joined.append([start,end])
        result[name]=joined
    return dict(result)

def original_trace(folder):
    trace=read(folder/"trace.compact.json.gz")
    lanes=defaultdict(list)
    for e in trace["events"]:
        detail=trace["details"][e[2]]
        lanes[detail[2]].append(e[:2])
    return merged(lanes)

def timeline(path,name,before,after,total_before,total_after):
    keys=[k for k in NAMES if k in before or k in after]
    height=180+2*(80+27*len(keys))+100
    image=Image.new("RGB",(1920,height),"white")
    d=ImageDraw.Draw(image)
    d.text((48,24),name,font=font(36,True),fill="#163744")
    d.text((50,80),"完整 grid 竞争中的物理 CTA 0，资源区间按同一横轴绘制。单位 µs",font=font(22),fill="#4c6470")
    limit=max(total_before,total_after)
    left,right=210,1830
    for index,(label,lanes,total) in enumerate((("寻优前",before,total_before),("寻优后",after,total_after))):
        top=150+index*(80+27*len(keys))
        d.text((48,top),f"{label}   完整算子 {total:.4f} µs",font=font(26,True),fill="#163744")
        for j,key in enumerate(keys):
            y=top+44+27*j
            d.text((50,y),NAMES[key],font=font(18),fill="#334e5b")
            d.line((left,y+19,right,y+19),fill="#ecf1f3",width=1)
            for a,b in lanes.get(key,[]):
                x0=left+(right-left)*a/limit
                x1=left+(right-left)*b/limit
                d.rectangle((x0,y+3,max(x0+.55,x1),y+16),fill=PALETTE[j%len(PALETTE)])
        axis=top+44+27*len(keys)
        for tick in range(6):
            x=left+(right-left)*tick/5
            d.text((x-15,axis),f"{limit*tick/5:.2f}",font=font(17),fill="#4c6470")
    d.text((50,height-48),"CTA 0 可提前完成，完整网格时间包含其他 CTA 与末尾写回。图中服务泳道同时着色表示资源重叠。",font=font(20),fill="#4c6470")
    image.save(path)

def diagrams(out):
    # The rows compare the same dependency at two schedules. Box widths are conceptual.
    cards = [
        ("async-copy", "搬运路径", "绕过 CU KVD 后，哪些服务还要执行？",
         [("原路径", ["HBM / LLC", "CE L2", "CU KVD", "写入 CU TSM", "消费者"]),
          ("候选路径", ["HBM / LLC", "CE L2", "直接交付", "写入 CU TSM", "消费者"])],
         "看完整网格的 KVD 读字节是否下降，再查 HBM 读量与末尾写回。缓存命中改变时，绕过 KVD 也可能增加下层流量。"),
        ("row-batch", "向量执行粒度", "短行如何共享 SIMD 发射粒度？",
         [("逐行发射", ["短行 A", "粒度填充", "短行 B", "粒度填充", "等待两行"]),
          ("独立行打包", ["合并前驱", "A 与 B 同批", "尾部填充", "分别写回", "等待两行"])],
         "比较有用元素、执行元素和 SIMD 服务周期。出现 shuffle 时，需要证明各行 lane 分组独立；候选的计时优势本身无法证明这一点。"),
        ("window", "在途窗口", "限制迭代推进怎样影响竞争？",
         [("较宽窗口", ["tile A 在途", "tile B 在途", "tile C 在途", "共享资源排队", "最后完成"]),
          ("收窄窗口", ["tile A 在途", "tile B 在途", "等待窗口", "tile C 推进", "最后完成"])],
         "较小窗口可能减少竞争，也可能暴露等待。比较完整 grid 的最后完成周期，结合访存层级流量与 CTA 局部空档判读。")]
    for key, tag, title, tracks, caption in cards:
        pic=Image.new("RGB",(1500,470),"#f7fafb")
        d=ImageDraw.Draw(pic)
        d.text((48,20),tag,font=font(20,True),fill="#14736e")
        d.text((48,56),title,font=font(34,True),fill="#153443")
        for idx,(name,segments) in enumerate(tracks):
            y=152+95*idx
            d.text((48,y+12),name,font=font(23,True),fill="#203e4e")
            for j,segment in enumerate(segments):
                x=235+j*240
                d.rounded_rectangle((x,y,x+197,y+56),10,fill=("#e0eaf3" if idx==0 else "#d5eee5"))
                d.text((x+98,y+27),segment,anchor="mm",font=font(21),fill="#203e4e")
                if j<4:
                    d.line((x+198,y+28,x+232,y+28),fill="#587486",width=3)
                    d.polygon([(x+232,y+28),(x+222,y+23),(x+222,y+33)],fill="#587486")
        for i in range(0,len(caption),55):
            d.text((48,337+35*(i//55)),caption[i:i+55],font=font(23),fill="#304f60")
        pic.save(out/"images"/(key+".png"))

def num(x, digits=4):
    return "—" if x is None else f"{x:,.{digits}f}"

def esc(x):
    return html.escape(str(x))

def link(path,label):
    return f'<a href="{esc(path)}">{esc(label)}</a>'

def stat(result,section,key):
    return (result.get(section) or {}).get(key,0)

def case_evidence(before,after,mode,first,last):
    if after is None:
        return '<p>可采用方案的耗时与流水图需要候选回执及对应的源审计。</p>'
    records=[]
    for label,section,key,unit in (
            ("KVD 读取","memory_stats","bytes:KVD:read","B"),
            ("L2 读取","memory_stats","bytes:L2:read","B"),
            ("HBM 读取","memory_stats","bytes:HBM:read","B"),
            ("最终写回","memory_stats","final_writeback_bytes","B"),
            ("有效向量元素","work","useful_elements","个"),
            ("执行向量元素（含填充）","work","executed_elements","个"),
            ("SIMD 服务","physical_service_cycles","cu:SIMD","周期"),
            ("SHFL 服务","physical_service_cycles","cu:SHFL","周期"),
            ("Cube 服务","physical_service_cycles","cu:CUBE","周期"),
            ("TSM 服务","physical_service_cycles","cu:TSM","周期")):
        a,b=stat(before,section,key),stat(after,section,key)
        if a or b: records.append((label,a,b,unit))
    def movement(key):
        a,b=stat(before,"memory_stats",key),stat(after,"memory_stats",key)
        return f'{num(a,0)} → {num(b,0)} B'
    sentences=[]
    if mode=="baseline":
        sentences.append("可采用的候选中，保留基线取得最短或并列最短时间。此项没有已验证的调度收益。")
    else:
        delta=before["microseconds"]-after["microseconds"]
        sentences.append(f'完整网格缩短 {num(delta)} µs，减少 {num(before["cycles"]-after["cycles"],1)} 个模型周期。')
        if mode in ("async","combined","rowbatch"):
            sentences.append(f'检查 CE L2 到 TSM 的直接搬运路径，CU KVD 读取为 {movement("bytes:KVD:read")}，HBM 读取为 {movement("bytes:HBM:read")}。')
        if mode in ("combined","rowbatch","vector"):
            ae=stat(before,"work","executed_elements"); be=stat(after,"work","executed_elements")
            av=stat(before,"physical_service_cycles","cu:SIMD"); bv=stat(after,"physical_service_cycles","cu:SIMD")
            sentences.append(f'向量批处理的执行元素为 {num(ae,0)} → {num(be,0)}，SIMD 服务周期为 {num(av,1)} → {num(bv,1)}。')
        if mode.startswith("window"):
            sentences.append("候选改变在途迭代数，资源争用与跨迭代重叠共同决定收尾时间。")
        if mode.startswith("head"):
            sentences.append("把64个相互独立的查询头分给多个CTA，各头仍按原64-key块次序执行在线softmax，保留BF16概率舍入和原逐头归约链。增加CU并行度缩短关键路径，同时重复读取KV会增加总访存与TSM服务。保留原每CTA寄存器与TSM预算；已核验DSL输出覆盖和数值，尚未验证新生成机器码或实机加速。")
        if mode.startswith("direct"):
            sentences.append("逐CTA、逐线程枚举原device TIR，证明TSM中继前后由同线程搬运同一字节、相同类型和向量宽度，且没有其他共享内存消费者。移除中继降低TSM服务，算术、舍入与非TSM工作保持不变；已验证device IR，未做机器码或实机测试。")
    lane_rows=[]
    for k in sorted(first.keys()|last.keys()):
        a=sum(e-s for s,e in first.get(k,[])); b=sum(e-s for s,e in last.get(k,[]))
        lane_rows.append((abs(b-a),k,a,b))
    lane_rows.sort(reverse=True)
    if lane_rows and lane_rows[0][0]>1e-7:
        _,k,a,b=lane_rows[0]
        sentences.append(f'CTA 0 忙区间变化最大的是 {NAMES.get(k,k)}，该泳道忙时 {num(a)} → {num(b)} µs。')
    return ('<p>'+''.join(sentences)+'</p><details><summary>完整网格资源回执与 CTA 0 泳道忙时</summary>'
            '<table><tr><th>全网格计数</th><th>原 DSL</th><th>寻优后 DSL</th><th>单位</th></tr>'+
            ''.join(f'<tr><td>{label}</td><td>{num(a,1)}</td><td>{num(b,1)}</td><td>{u}</td></tr>' for label,a,b,u in records)+
            '</table><table><tr><th>CTA 0 泳道忙时（并集）</th><th>原 DSL / µs</th><th>寻优后 DSL / µs</th></tr>'+
            ''.join(f'<tr><td>{esc(NAMES.get(k,k))}</td><td>{num(a)}</td><td>{num(b)}</td></tr>' for _,k,a,b in lane_rows)+
            '</table></details>')

def build(out):
    baseline=read(out/"baseline.json")["cases"]
    validation=load_validations(out)
    audits=read(out/"source-audit.json") if (out/"source-audit.json").exists() else {}
    images=out/"images"; images.mkdir(exist_ok=True)
    diagrams(out)
    rows=[];details=[];selected=[];chartdata=[]
    for index,case in enumerate(baseline):
        name=case["name"];folder=out/"cases"/name
        runs={p.name.split(".")[0]:read(p) for p in folder.glob("*.result.json.gz")}
        before=runs.get("baseline"); audit=audits.get(name,{})
        checks=validation.get(name,{})
        orig=case["ppu15_us"]
        matched=bool(before and abs(before["microseconds"]-orig)<=max(1e-8,orig*1e-9)
                     and before["parameters_equal"])
        valid={m:r for m,r in runs.items() if m not in ("baseline","l2read") and matched and audit.get("passed") is True and
               checks.get(m,{}).get("eligible") is True and checks.get(m,{}).get("passed") is True and
               r["parameters_equal"] and before["profile_sha256"]==r["profile_sha256"] and
               (r["grid"]==before["grid"] or (checks[m].get("grid_equivalence") and checks[m].get("output_unique_writer")))}
        if valid:
            valid["baseline"]=before
            mode,best=min(valid.items(),key=lambda item:(item[1]["cycles"],item[0]!="baseline",item[0]))
        else: mode,best=("baseline",before) if matched and audit.get("passed") is True else (None,None)
        old=before["microseconds"] if before else None
        now=best["microseconds"] if best else None
        gain=100*(1-now/old) if best else None
        accepted=sum(m!="baseline" for m in valid)
        selected.append(dict(name=name,mode=mode,historical_us=orig,baseline_us=old,
                             optimized_us=now,gain_pct=gain,shape=case["shapes"],family=case["family"],
                             verified_candidates=accepted,finished_candidates=len(runs)-int(before is not None),
                             source_passed=audit.get("passed") is True,baseline_matched=matched))
        rows.append(f'<tr><td><a href="#case{index}">{esc(name)}</a></td><td>{num(orig)}</td><td>{num(old)}</td><td>{num(now)}</td><td>{num(gain,3)}</td><td>{mode or "待核验"}</td></tr>')
        pre=merged(before["lanes"]) if before else original_trace(out/"source"/name)
        post=merged(best["lanes"]) if best else {}
        png=images/(name+".png")
        if best: timeline(png,name,pre,post,old,now)
        chartdata.append(dict(name=name,before=pre,after=post,before_us=old or orig,after_us=now))
        trial=[]
        for m,r in sorted(runs.items()):
            v=checks.get(m,{})
            decision=(("与原表及配置一致" if matched else "待核对") if m=="baseline" else
                      ("可采用" if m in valid else ("仅探索" if v.get("eligible") is False else "待核验")))
            reason=v.get("reason") or ""
            ln=link(f'cases/{name}/{m}.result.json.gz','计时回执')
            trial.append(f'<tr><td>{esc(m)}</td><td>{num(r["microseconds"])}</td><td>{num(r["cycles"],2)}</td><td>{decision}</td><td>{esc(reason)}</td><td>{ln}</td></tr>')
        shape=' · '.join(f'{esc(k)}={esc(v)}' for k,v in case["shapes"].items())
        source_note=("通过源结构核验" if audit.get("passed") is True else ("源核验未通过" if audit else "等待源核验"))
        note=esc(audit.get("reason",""))
        status="保留基线" if mode=="baseline" else (f'选用 {esc(mode)}' if mode else "等待可采用方案")
        artifact=link(f"images/{name}.png","下载同尺度前后流水 PNG") if best else ''
        details.append(f'<section id="case{index}"><h2>{esc(name)}</h2><p>{esc(case["family"])} · {shape} · {status}</p><p>{source_note}。{note}</p>'+
                       case_evidence(before,best,mode,pre,post)+
                       '<div class="timeline" data-i="'+str(index)+'"></div><p>'+artifact+'</p>'+
                       '<details><summary>候选计时与核验记录</summary><table><tr><th>方案</th><th>µs</th><th>周期</th><th>判定</th><th>核验说明</th><th>数据</th></tr>'+
                       ''.join(trial)+'</table></details></section>')
    complete=[x for x in selected if x["mode"]]
    faster=[x for x in complete if x["gain_pct"]>1e-8]
    n=len(selected); nb=sum(x["baseline_us"] is not None for x in selected)
    na=sum(x["source_passed"] for x in selected)
    med=num(statistics.median(x["gain_pct"] for x in faster),3)+'%' if faster else '—'
    status=f'{n} 个测试点中，{nb} 个完成基线复跑，{na} 个通过源结构核验，{len(complete)} 个已有可采用候选的同条件比较。{len(faster)} 个缩短仿真时间，改善项的耗时降幅中位数为 {med}。'
    save(out/"selected.json",selected)
    prov=read(out/"provenance.json")
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeepSeek V4.1 · PPU1.5 DSL 寻优总结</title><style>
body{margin:0;background:#edf2f4;color:#173744;font:16px/1.65 "Microsoft YaHei",sans-serif}main{max-width:1480px;margin:auto;padding:24px}header,section{background:white;margin:20px 0;padding:clamp(16px,3vw,38px);border-radius:10px;border:1px solid #d4e0e5;overflow-x:auto}h1{font-size:34px}h2{font-size:23px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;border-bottom:1px solid #dce6ea;text-align:right}td:first-child,th:first-child{text-align:left}a{color:#126979}img{max-width:100%}canvas{width:100%;display:block}.toolbar,nav{display:flex;gap:14px;flex-wrap:wrap}input{width:110px}summary{cursor:pointer;padding:6px;color:#146c69}code{overflow-wrap:anywhere}section:target{outline:2px solid #12786e}</style>
<main><header><h1>DeepSeek V4.1 · PPU1.5 DSL 寻优总结</h1><p>'''+status+'''</p><nav><a href="#summary">逐项对照</a><a href="#methods">调度原理</a><a href="#audit">正确性证据</a><a href="#files">复现材料</a></nav></header>
<section id="summary"><h2>逐项对照</h2><p>原表取 PPU 1.5 预测列。耗时降幅按同条件基线与寻优后计算；并列时保留基线。横线表示缺少复跑或可采用候选。每行可打开该算子的图和候选记录。</p>
<table><tr><th>算子与测试点</th><th>原表 / µs</th><th>寻优前复跑 / µs</th><th>寻优后 / µs</th><th>耗时降幅 / %</th><th>方案</th></tr>'''+''.join(rows)+'''</table></section>
<section id="methods"><h2>不同调度如何改变 PPU1.5 服务时间</h2><p>各图表示候选对数据通路或依赖关系的改变。算子详情中的字节数、服务周期和同尺度流水用于检验这些机制。多个 CTA 和不同资源可同时工作，服务周期不能相加推算全网格耗时。</p><img src="images/async-copy.png" alt="经 KVD 与直接交付到 TSM 的路径"><img src="images/row-batch.png" alt="逐行发射与独立行打包"><img src="images/window.png" alt="宽窗口与窄窗口的迭代推进"></section>
<section id="audit"><h2>正确性证据与测量口径</h2><p>源审计与候选核验分别保留逐项结论。可采用方案必须同时具备与原表吻合的基线、相同 profile 与 grid、通过的源结构核验和可采用的候选核验。流水图使用冷缓存、完整网格仿真中物理 CTA 0 的服务区间，横轴统一为微秒。全网格耗时还包含其他 CTA 和末尾写回。CTA 的局部空白不能直接归因为设备停顿。</p>
<p>结构核验支持其覆盖范围内的地址、工作量与依赖结论。本轮源侧核验涵盖编译阶段关联、实际绑定、整数输入哈希和有效参数；GEMM 另核对 2MNK 与 BF16 输出字节。张量数值误差、实际 PPU 指令生成及芯片性能需要分别验证。仅探索的候选保留计时供复核。</p>
<p><a href="source-audit.json">逐算子源审计</a> · <a href="validation.json">候选核验</a> · <a href="provenance.json">配置与版本</a></p></section>'''+''.join(details)+'''
<section id="files"><h2>复现材料</h2><p>基线引擎提交 <code>'''+esc(prov["engine_commit"])+'''</code>。归档输入在 source/，候选 DSL、审计记录、计时回执及 CTA 0 泳道在 cases/。工作流使用 code/ 中的实验、审计及制图脚本。</p>
<p><a href="原始耗时对照.html">原始耗时对照</a> · <a href="selected.json">寻优结果 JSON</a> · <a href="code/experiment.py">候选生成与仿真</a> · <a href="code/report.py">图表生成</a></p></section></main>'''

    page+='<script id="traces" type="application/json">'+json.dumps(chartdata,separators=(",",":")).replace("</","<\\/")+'</script>'
    page+='''<script>
const data=JSON.parse(document.querySelector('#traces').textContent);
const colors=['#237e75','#3f74ac','#c3832c','#87639d','#bb5b69','#597a39'];
for(const box of document.querySelectorAll('.timeline')){
 const item=data[+box.dataset.i];if(item.after_us===null){box.textContent='等待完整回放。';continue}
 const keys=[...new Set([...Object.keys(item.before),...Object.keys(item.after)])];
 const limit=Math.max(item.before_us,item.after_us);
 const bar=document.createElement('div');bar.className='toolbar';bar.innerHTML='<label>起点 µs <input type="number" min="0" step="any" value="0"></label><label>终点 µs <input type="number" min="0" step="any"></label><button>恢复全程</button>';
 box.append(bar);const [lo,hi]=bar.querySelectorAll('input');hi.value=limit;
 const canvases=[];
 for(const [label,lanes,time] of [['原始 DSL',item.before,item.before_us],['寻优后 DSL',item.after,item.after_us]]){
  const title=document.createElement('p');title.textContent=label+' · 完整网格 '+time.toFixed(4)+' µs';box.append(title);
  const canvas=document.createElement('canvas');box.append(canvas);canvases.push([canvas,lanes]);
 }
 function draw(){let a=+lo.value,b=+hi.value;if(!(b>a))return;for(const [c,lanes] of canvases){
  const w=Math.max(700,box.clientWidth),h=keys.length*23+35,dpr=devicePixelRatio||1;
  c.width=w*dpr;c.height=h*dpr;c.style.height=h+'px';const ctx=c.getContext('2d');ctx.scale(dpr,dpr);ctx.font='12px sans-serif';
  keys.forEach((key,j)=>{let y=23*j;ctx.fillStyle='#173744';ctx.fillText(key,0,y+14);ctx.fillStyle=colors[j%colors.length];
   for(const [s,e] of lanes[key]||[]){if(e<a||s>b)continue;let x=130+(w-150)*(Math.max(s,a)-a)/(b-a),end=130+(w-150)*(Math.min(e,b)-a)/(b-a);ctx.fillRect(x,y+3,Math.max(.5,end-x),12)}
  });
  ctx.fillStyle='#58717e';for(let k=0;k<=5;k++)ctx.fillText((a+(b-a)*k/5).toFixed(3),130+(w-160)*k/5,h-5);
 }}
 lo.oninput=hi.oninput=draw;bar.querySelector('button').onclick=()=>{lo.value=0;hi.value=limit;draw()};draw();window.addEventListener('resize',draw);
}
</script></html>'''
    (out/"寻优总结.html").write_text(page,encoding="utf8")
    print(status)

if __name__=="__main__":build(Path(sys.argv[1]))
