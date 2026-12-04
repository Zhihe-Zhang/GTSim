"""Preserve the separately audited PPU 1.5 tuning columns when publishing ISSUE 16."""

import json
import math


def add_tuning_columns(page, tuning):
    if "const TUNING=" in page:
        return page
    page = page.replace("</style>", ".sort-btn{border:0;background:transparent;cursor:pointer;color:#14736e}</style>")
    anchor = '<th class="num">1.5 历史预测 / µs</th>'
    assert page.count(anchor) == 1
    page = page.replace(anchor, anchor + '<th class="num">1.5 DSL 寻优后 / µs</th><th class="num">1.5 DSL 耗时降低</th><th>1.5 DSL 方案</th>')
    cell = '<td class="num value">${predicted(c,\'ppu15_us\',DATA.viewer15)}</td>'
    assert page.count(cell) == 1
    page = page.replace(cell, cell + '''
 <td class="num">${TUNING[c.name]?fmt(TUNING[c.name].after):'—'}</td>
 <td class="num">${TUNING[c.name]?TUNING[c.name].gain.toFixed(2)+'%':'—'}</td>
 <td>${TUNING[c.name]?esc(TUNING[c.name].mode||'baseline'):'—'}</td>''')
    note = '<p class="intro small">PPU 1.5 DSL 寻优列保留远程提交 21a4fe3 的结果与证据，其降幅按该次基线计算；未纳入本次 ISSUE 16 的 PPU 1.7 复核。<a href="../tuning/ppu15-batch-20261203/README.md">查看来源</a>。</p>'
    page = page.replace('<table>', note + '<table>', 1)
    keys = {
        '1.5 热态 / µs': 'hot', '1.5 冷态 / µs': 'cold',
        '1.5 历史预测 / µs': 'ppu15_us', '1.5 DSL 寻优后 / µs': 'tuned',
        '1.5 DSL 耗时降低': 'gain', '1.5 热态误差': 'error15_hot_pct',
        '1.5 冷态误差': 'error15_cold_pct', '1.7 历史预测 / µs': 'ppu17_us',
        '1.7 修正基线 / µs': 'ppu17_corrected_baseline_us',
        '1.7 复核后最优 / µs': 'ppu17_optimized_us', '历史 1.7 / 1.5 比较': 'speedup',
    }
    for title, key in keys.items():
        page = page.replace(f'<th class="num">{title}</th>', f'<th class="num">{title}<button class="sort-btn" data-sort="{key}" title="升序/降序">↕</button></th>')
    script = 'const TUNING=' + json.dumps(tuning, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/') + ';\n'
    script += '''let sortKey=null,sortDir=1;
function sortValue(c,k){if(k==='hot')return c.hardware?.hot_median_us;if(k==='cold')return c.hardware?.cold_median_us;if(k==='tuned')return TUNING[c.name]?.after;if(k==='gain')return TUNING[c.name]?.gain;return c[k];}
function sortedCases(cs){if(!sortKey)return cs;return [...cs].sort((a,b)=>{const x=sortValue(a,sortKey),y=sortValue(b,sortKey);if(x==null&&y==null)return a.name.localeCompare(b.name);if(x==null)return 1;if(y==null)return -1;return (x-y)*sortDir||a.name.localeCompare(b.name);});}
'''
    page = page.replace('function render(){', script + "function render(){\n document.querySelectorAll('.sort-btn').forEach(b=>b.textContent=b.dataset.sort===sortKey?(sortDir===1?'↑':'↓'):'↕');", 1)
    page = page.replace('const cs=DATA.cases.filter(matches);', 'const cs=sortedCases(DATA.cases.filter(matches));')
    page = page.replace("$('group').onchange=render;", "document.querySelectorAll('.sort-btn').forEach(b=>b.onclick=()=>{const k=b.dataset.sort;if(k===sortKey)sortDir*=-1;else{sortKey=k;sortDir=1;}render();});$('group').onchange=render;", 1)
    return page


def add_a6_column(page, timings):
    start = page.index('const DATA=') + len('const DATA=')
    data, end = json.JSONDecoder().raw_decode(page[start:])
    cases = [case for case in data['cases'] if case['backend'] == 'tilelang']
    if len(cases) != len(timings) or {c['name'] for c in cases} != set(timings):
        raise ValueError('A6 timings do not match the TileLang cases')
    for case in cases:
        value = timings[case['name']]
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid A6 timing: ' + case['name'])
        case['a6_optimized_us'] = value
    packed = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    page = page[:start] + packed + page[start + end:]
    if 'data-sort="a6_optimized_us"' in page:
        return page
    header = '<th class="num">A6寻优 / µs<button class="sort-btn" data-sort="a6_optimized_us" title="升序/降序">↕</button></th>'
    cell = ' <td class="num value">${c.a6_optimized_us==null?"—":c.a6_optimized_us.toFixed(4)}</td>'
    for anchor, addition in [('<th>实测状态</th>', header), (' <td><span class="badge ${c.hardware?', cell + '\n')]:
        if page.count(anchor) != 1:
            raise ValueError('Unexpected comparison page layout: ' + anchor)
        page = page.replace(anchor, addition + anchor)
    return page


def update_comparisons(result):
    snapshot = result / 'DeepSeek-V4.1-PPU15-dsl-optimization.json'
    if not snapshot.exists():
        return
    tuning = json.loads(snapshot.read_text(encoding='utf-8'))['cases']
    for name in ('DeepSeek-V4.1-PPU15-tile-time-comparison.html', 'DeepSeek-V4.1-PPU17-tile-time-comparison.html'):
        path = result / name
        page = add_tuning_columns(path.read_text(encoding='utf-8'), tuning)
        if name == 'DeepSeek-V4.1-PPU15-tile-time-comparison.html':
            a6_path = result / 'DeepSeek-V4.1-A6-optimized.json'
            if a6_path.exists():
                page = add_a6_column(page, json.loads(a6_path.read_text(encoding='utf-8')))
        path.write_text(page, encoding='utf-8', newline='\n')
