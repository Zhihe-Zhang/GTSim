"""Join the PPU 1.5 and 1.7 result sets without changing either simulation."""
import argparse
import json
import math
from pathlib import Path

from build_gtsim_pages import html_page
from hardware_results import attach_hardware, load_hardware
from model_cases import important_cases


SCRIPT = r'''
function predicted(c,key,viewer){return c[key]==null?'—':`<a href="${viewer}#${encodeURIComponent(c.name)}">${fmt(c[key])}</a>`}
function render(){
 const cs=DATA.cases.filter(matches);$('count').textContent=cs.length;
 $('body').innerHTML=cs.map(c=>`<tr>
 <td>${c.ppu15_us==null?`<span class="case-name">${esc(c.name)}</span>`:`<a class="case-name" href="${DATA.viewer15}#${encodeURIComponent(c.name)}">${esc(c.name)}</a>`}<div class="table-shape">${esc(shape(c))}</div><div class="small muted">${esc(c.source_symbol)} · ${esc(c.family)}</div></td>
 <td>${c.backend==='tilelang'?'TileLang':'PyTorch'}</td>
 <td class="num">${hardwareValue(c,'hot_median_us')}</td>
 <td class="num">${hardwareValue(c,'cold_median_us')}</td>
 <td class="num value">${predicted(c,'ppu15_us',DATA.viewer15)}</td>
 <td class="num">${pct(c.error15_hot_pct)}</td>
 <td class="num">${pct(c.error15_cold_pct)}</td>
 <td class="num value">${predicted(c,'ppu17_us',DATA.viewer17)}</td>
 <td class="num value" title="${esc(c.optimization17_mode||'')}">${c.ppu17_optimized_us==null?'—':`${fmt(c.ppu17_optimized_us)}<div class="small muted">较原 1.7 −${c.optimization17_reduction_pct.toFixed(2)}%</div>`}</td>
 <td class="num">${c.speedup==null?'—':`${c.speedup.toFixed(3)}×<div class="small muted">耗时 −${c.time_reduction_pct.toFixed(2)}%</div>`}</td>
 <td class="num value">${c.a6_optimized_us==null?'—':c.a6_optimized_us.toFixed(4)}</td>
 <td><span class="badge ${c.hardware?.status==='failed'?'warn':''}">${c.hardware?.status==='failed'?'失败':c.hardware?'通过':'待提供'}</span><div class="small muted">${c.ppu15_us==null?'无仿真结果':'两版仿真已完成'}</div></td></tr>`).join('');
}
$('group').onchange=render;$('backend').onchange=render;$('search').oninput=render;render();
'''


def attach_optimization(rows, path):
    """Join checked winners only when workload, profile and baseline all match."""
    if not path.exists():
        return None
    data=json.loads(path.read_text(encoding='utf-8'))
    metadata=data['metadata']
    indexed={r['name']:r for r in data['rows']}
    simulated={r['name']:r for r in rows if r['ppu17_us'] is not None}
    if (len(data['rows'])!=49 or len(indexed)!=49 or set(indexed)!=set(simulated)
            or metadata['winners_rechecked']!=49 or metadata['pending']
            or metadata['pending_combinations']):
        raise ValueError('expected 49 completed and independently rechecked optimization results')
    for name,row in simulated.items():
        best=indexed[name]
        if (best['family']!=row['family'] or best['shapes']!=row['shapes']
                or metadata['profile_sha256']!=row['profile17_sha256']
                or not math.isclose(best['baseline_us'],row['ppu17_us'],rel_tol=1e-10)):
            raise ValueError('optimization baseline mismatch: '+name)
        value=best['best_us']
        if not math.isfinite(value) or value<=0:
            raise ValueError('invalid optimized timing: '+name)
        row.update(ppu17_optimized_us=value,
                   optimization17_reduction_pct=(1-value/row['ppu17_us'])*100,
                   optimization17_mode=best['origin']+' / '+best['mode'])
    return dict(metadata,source_file=path.name)


def build(base, target, output, hardware_path=None, optimization_path=None):
    hardware=load_hardware(hardware_path)
    first=json.loads((base/'summary.json').read_text(encoding='utf-8'))
    second=json.loads((target/'summary.json').read_text(encoding='utf-8'))
    indexed={c['name']:c for c in second['cases']}
    names={c['name'] for c in first['cases']}
    if len(names)!=49 or len(first['cases'])!=49 or len(indexed)!=49 or len(second['cases'])!=49 or names!=set(indexed):
        raise ValueError('expected the same 49 unique TileLang cases')
    rows=[]
    for a in first['cases']:
        b=indexed[a['name']]
        ra=json.loads((base/a['name']/'report.json').read_text(encoding='utf-8'))
        rb=json.loads((target/a['name']/'report.json').read_text(encoding='utf-8'))
        for key in ('family','shapes','options','source_symbol'):
            if a[key]!=b[key]:
                raise ValueError(f"case mismatch: {a['name']} {key}")
        for key in ('input_sha256','inputs_sha256','implementation_sha256','model'):
            if ra[key]!=rb[key]:
                raise ValueError(f"report mismatch: {a['name']} {key}")
        for case,report in ((a,ra),(b,rb)):
            t=case['predicted_us']
            if case['status']!='simulated' or report['status']!='simulated' or not math.isfinite(t) or t<=0 or t!=report['microseconds']:
                raise ValueError('invalid simulation result: '+a['name'])
        t15,t17=a['predicted_us'],b['predicted_us']
        measured=a.get('measured_us')
        rows.append(dict(a,ppu15_us=t15,ppu17_us=t17,speedup=t15/t17,
                         time_reduction_pct=(1-t17/t15)*100,
                         error15_pct=None if measured is None else (t15/measured-1)*100,
                         profile15_sha256=ra['profile_sha256'],profile17_sha256=rb['profile_sha256']))
    for row in rows:
        attach_hardware(row,hardware,row['ppu15_us'])
        row.pop('error15_pct',None)
    if hardware:
        for spec in important_cases():
            if spec['backend']!='tilelang' and spec['name'] in hardware['rows']:
                rows.append(attach_hardware(dict(spec,status='not_simulated',predicted_us=None,
                    ppu15_us=None,ppu17_us=None,speedup=None,time_reduction_pct=None),hardware))
    for row in rows:
        row.update(ppu17_optimized_us=None,optimization17_reduction_pct=None,optimization17_mode=None)
    optimization_path=optimization_path or output.parent/'DeepSeek-V4.1-PPU17-tile-optimization.json'
    optimization=attach_optimization(rows,optimization_path)
    a6_path=output.parent/'DeepSeek-V4.1-A6-optimized.json'
    if a6_path.exists():
        a6=json.loads(a6_path.read_text(encoding='utf-8'))
        if set(a6)!=names or any(not math.isfinite(v) or v<=0 for v in a6.values()):
            raise ValueError('invalid A6 optimized timings')
        for row in rows:
            if row['backend']=='tilelang':
                row['a6_optimized_us']=a6[row['name']]
    data=dict(cases=rows,viewer15=first['viewer'],viewer17=second['viewer'],
              device_label='PPU 1.5 / PPU 1.7',
              evidence_name=base.name+' 和 '+target.name,
              scenario_note='原始 1.5 / 1.7 预测使用同一 TileLang IR、Shape、静态索引和 GTSim 实现。PPU 1.7 未提供的参数继承 PPU 1.5；下面的性能提升是预测值。')
    if optimization:
        data['optimization17_metadata']=optimization
        data['scenario_note']+=' 1.7 优化后列采用固定硬件参数下的分块与调度寻优结果，49 项最佳方案均独立复跑一致。'
    if hardware:
        data['hardware_metadata']=hardware['metadata']
        passed=sum(r['hardware'] is not None and r['hardware']['status']=='passed' for r in rows)
        failed=sum(r['hardware'] is not None and r['hardware']['status']=='failed' for r in rows)
        data['intro_note']=f"{len(rows)} 个用例 · 49 个 TileLang · PPU 1.5 内网实测：{passed} 通过、{failed} 失败"
        data['scenario_note']+=' 实测按用例名与后端关联；原始计时协议及编译日志未随汇总表提供。'
    body='''<div class="card"><div class="toolbar"><select id="group"><option value="">全部分类</option></select><select id="backend"><option value="">全部后端</option><option value="tilelang">TileLang</option><option value="pytorch_model">PyTorch</option></select><input id="search" placeholder="筛选用例 / Shape"><span>显示 <b id="count">0</b> 个用例</span><a class="right" href="'''+data['viewer15']+'''">1.5 流水 ↗</a><a href="'''+data['viewer17']+'''">1.7 流水 ↗</a></div>
<div class="tablewrap"><table><thead><tr><th>用例 / Shape</th><th>后端</th><th class="num">1.5 热态 / µs</th><th class="num">1.5 冷态 / µs</th><th class="num">1.5 预测 / µs</th><th class="num">1.5 热态误差</th><th class="num">1.5 冷态误差</th><th class="num">1.7 预测 / µs</th><th class="num">1.7 优化后 / µs</th><th class="num">1.7 预测提升</th><th class="num">A6寻优 / µs</th><th>实测状态</th></tr></thead><tbody id="body"></tbody></table></div></div>
<p class="intro small">时间单位均为 µs。热态、冷态分别保留原始中位数；冷态比热态快的个别结果也按原表保留。误差 = (PPU 1.5 预测 / 对应实测 − 1) × 100%，负值表示预测偏快。<br>PPU 1.7 加速比 = T15/T17；耗时降低 = (1 − T17/T15) × 100%。新增优化列中的降幅相对原始 PPU 1.7 预测计算；原有“1.7 预测提升”仍比较原始 1.7 与 1.5。优化结果见 <a href="DeepSeek-V4.1-PPU17-tile-optimization.json">优化记录</a>。PPU 1.7 暂无实卡测量。PyTorch 用例仅展示实测，不填入其他实现的仿真值。失败项无耗时、无误差；通过不代表已逐项核验编译产物。<br>数据来源：用户于 2026-12-03 提供的内网实测汇总，见 <a href="DeepSeek-V4.1-PPU15-hardware.json">原始数值与来源记录</a>。流水图仍为 GTSim 生成。</p>'''
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(html_page('DeepSeek V4.1 · PPU 1.5 / 1.7 算子耗时对照',body,data,SCRIPT),encoding='utf-8',newline='\n')
    output.with_suffix('.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(f'Joined {len(rows)} cases: {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--target',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--hardware',type=Path,help='PPU 1.5 hot/cold median JSON')
    parser.add_argument('--optimization',type=Path,help='Checked PPU 1.7 optimization results; defaults to the result-directory snapshot')
    args=parser.parse_args()
    build(args.base,args.target,args.output,args.hardware,args.optimization)
