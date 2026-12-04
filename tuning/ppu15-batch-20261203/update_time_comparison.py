"""Add audited PPU1.5 DSL tuning columns to the original 1.5/1.7 table.

The original DATA and 1.5-versus-1.7 calculations stay intact. Re-run after
selected.json and validation.json change, then publish the generated HTML.
"""
import argparse
import html
import json
from pathlib import Path
from candidate_checks import load_validations

DEFAULT_ROOT = Path(r'C:\Users\hw\Desktop\资料\仿真\PPU竞分\寻优\20261203')
LOCAL_SOURCE = Path(r'C:\Users\hw\Documents\ChatGPT\仿真\GTSim\result\DeepSeek-V4.1-PPU15-tile-time-comparison.html')
REPO_SOURCE = Path(__file__).resolve().parents[2] / 'result' / 'DeepSeek-V4.1-PPU15-tile-time-comparison.html'
SOURCE = REPO_SOURCE if REPO_SOURCE.exists() else LOCAL_SOURCE


def add_a6_column(page, timings):
    marker = 'const DATA='
    start = page.index(marker) + len(marker)
    data, end = json.JSONDecoder().raw_decode(page[start:])
    cases = data['cases']
    if set(timings) != {case['name'] for case in cases} or len(cases) != len(timings):
        raise ValueError('A6 case names differ from the comparison table')
    for case in cases:
        case['a6_optimized_us'] = timings[case['name']]
    packed = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    page = page[:start] + packed + page[start + end:]
    key = 'a6_optimized_us'
    header = (f'<th class="num sort-head" data-sort="{key}"><span>A6寻优 / µs</span> '
              f'<button class="sort-btn" data-sort="{key}" title="升序/降序">↕</button></th>')
    anchors = [
        ('<th class="num sort-head" data-sort="ppu17_us">', header),
        (' <td class="num value"><a href="${DATA.viewer17}', ' <td class="num value">${c.a6_optimized_us.toFixed(4)}</td>\n'),
        ('ppu17_us:c=>c.ppu17_us', 'a6_optimized_us:c=>c.a6_optimized_us,'),
    ]
    for anchor, addition in anchors:
        if page.count(anchor) != 1:
            raise ValueError('unexpected comparison layout: ' + anchor)
        page = page.replace(anchor, addition + anchor)
    return page


def build(root: Path, source: Path, output: Path):
    original = source.read_text(encoding='utf-8-sig')
    selected = json.loads((root / 'selected.json').read_text(encoding='utf-8-sig'))
    validation = load_validations(root)
    audit = json.loads((root / 'source-audit.json').read_text(encoding='utf-8-sig'))
    assert len(selected) == len(audit) == 49
    tuning = {}
    for item in selected:
        name = item['name']
        mode = item['mode']
        if mode and mode != 'baseline':
            assert validation[name][mode]['passed'] and validation[name][mode]['eligible'], (name, mode)
        assert item['source_passed'] and item['baseline_matched'], name
        assert item['baseline_us'] is not None and item['optimized_us'] is not None, name
        tuning[name] = dict(before=item['baseline_us'], after=item['optimized_us'],
                            gain=item['gain_pct'], mode=mode,
                            verified_candidates=item['verified_candidates'])
    assert len(tuning) == 49

    heading = '<th class="num">PPU 1.5 预测 / µs</th>'
    replacement = (heading + '<th class="num">PPU 1.5 DSL 寻优后 / µs</th>'
                   '<th class="num">DSL 耗时降低</th><th>DSL 选用方案</th>')
    assert original.count(heading) == 1
    page = original.replace(heading, replacement)

    anchor = '<p class="intro small">加速比 ='
    details = ('<p class="intro small">PPU 1.5 DSL 寻优后列采用同一 basic 参数、原始 TileLang bundle 和完整 grid 的复跑结果。'
               'DSL 耗时降低 = (1 − 寻优后 ÷ 基线复跑) × 100%。数值是 GTSim 预测。'
               '原有 PPU 1.5 / 1.7 两列及跨版本加速比继续表示原始 DSL。'
               '源 bundle、候选 DSL、调度依赖与工作量的逐项核验见'
               ' <a href="https://github.com/17801155970/GTSim/tree/main/tuning/ppu15-batch-20261203/evidence">寻优证据</a>。'
               '基线是已经验证的最优方案时，前后时间相同。</p>')
    assert page.count(anchor) == 1
    page = page.replace(anchor, details + anchor)

    css_anchor = '</style><body>'
    assert page.count(css_anchor) == 1
    page = page.replace(css_anchor, '.tuning{background:#f0f8f6}.tuning-note{color:#467b6f;font-size:11px}</style><body>')

    script_anchor = 'const $=id=>document.getElementById(id)'
    assert page.count(script_anchor) == 1
    tuning_json = json.dumps(tuning, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    page = page.replace(script_anchor, 'const TUNING=' + tuning_json + ';\n' + script_anchor)

    row_anchor = ' <td class="num value"><a href="${DATA.viewer15}#${encodeURIComponent(c.name)}">${fmt(c.ppu15_us)}</a></td>'
    assert page.count(row_anchor) == 1
    row_replacement = (row_anchor + '\n'
                       ' <td class="num value tuning">${fmt(TUNING[c.name].after)}</td>\n'
                       ' <td class="num value tuning">${TUNING[c.name].gain.toFixed(2)}%</td>\n'
                       ' <td class="tuning"><span class="badge">${TUNING[c.name].mode===\'baseline\'?\'保留基线\':esc(TUNING[c.name].mode)}</span>'
                       '<div class="tuning-note">已核验 ${TUNING[c.name].verified_candidates} 个候选</div></td>')
    page = page.replace(row_anchor, row_replacement)
    sort_headers = {
        'PPU 1.5 实测 / µs':'measured_us', 'PPU 1.5 预测 / µs':'ppu15_us',
        'PPU 1.5 DSL 寻优后 / µs':'tuned_us', 'DSL 耗时降低':'tuning_gain',
        'PPU 1.7 预测 / µs':'ppu17_us', '预测加速比':'speedup',
        '预测耗时降低':'time_reduction_pct', '1.5 实测误差':'error15_pct'}
    for label,key in sort_headers.items():
        page = page.replace(f'<th class="num">{label}</th>',
            f'<th class="num sort-head" data-sort="{key}"><span>{label}</span> '
            f'<button class="sort-btn" data-sort="{key}" title="升序/降序">↕</button></th>')
    page = page.replace('.tuning{background:#f0f8f6}.tuning-note{color:#467b6f;font-size:11px}',
        '.tuning{background:#f0f8f6}.tuning-note{color:#467b6f;font-size:11px}'
        '.sort-head{white-space:nowrap}.sort-btn{border:0;background:transparent;color:#60788a;cursor:pointer;font-size:14px;padding:0 0 0 5px}.sort-btn:hover{color:#14736e}.sort-btn.active{color:#14736e;font-weight:700}')
    sort_js = '''
const SORT_KEYS={measured_us:c=>c.measured_us,ppu15_us:c=>c.ppu15_us,tuned_us:c=>TUNING[c.name]?.after,tuning_gain:c=>TUNING[c.name]?.gain,ppu17_us:c=>c.ppu17_us,speedup:c=>c.speedup,time_reduction_pct:c=>c.time_reduction_pct,error15_pct:c=>c.error15_pct};
let sortKey="tuning_gain",sortDir=-1;
function sortedCases(cs){if(!sortKey)return cs;const get=SORT_KEYS[sortKey];return [...cs].sort((a,b)=>{const x=get(a),y=get(b);if(x==null&&y==null)return a.name.localeCompare(b.name);if(x==null)return 1;if(y==null)return -1;return (Number(x)-Number(y))*sortDir||a.name.localeCompare(b.name);});}
'''
    page = page.replace('function render(){\n const cs=DATA.cases.filter(matches);', sort_js+'function render(){\n document.querySelectorAll(\'.sort-btn\').forEach(b=>{b.classList.toggle(\'active\',b.dataset.sort===sortKey);b.textContent=b.dataset.sort===sortKey?(sortDir===1?\'↑\':\'↓\'):\'↕\';});\n const cs=sortedCases(DATA.cases.filter(matches));')
    page = page.replace("$('group').onchange=render;$('search').oninput=render;render();", "document.querySelectorAll('.sort-btn').forEach(btn=>btn.onclick=()=>{const key=btn.dataset.sort;if(sortKey===key)sortDir*=-1;else{sortKey=key;sortDir=1;}render();});$('group').onchange=render;$('search').oninput=render;render();")
    assert page.count('PPU 1.5 DSL 寻优后 / µs') == 1
    assert page.count('TUNING[c.name].after') == 1
    output.parent.mkdir(parents=True, exist_ok=True)
    a6_path = REPO_SOURCE.with_name('DeepSeek-V4.1-A6-optimized.json')
    page = add_a6_column(page, json.loads(a6_path.read_text(encoding='utf-8')))
    output.write_text(page, encoding='utf-8')
    return tuning


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_ROOT / 'DeepSeek-V4.1-PPU15-tile-time-comparison.html')
    arguments = parser.parse_args()
    print('updated', len(build(arguments.root, arguments.source, arguments.output)), 'cases')

