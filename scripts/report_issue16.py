"""Publish the completed ISSUE 16 replay, preserving pre-fix reports verbatim."""

import argparse
from collections import Counter
import copy
import gzip
import hashlib
import json
from pathlib import Path
import re
from gtsim_comparison_columns import update_comparisons


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def embedded(html):
    start = html.index("const DATA=") + len("const DATA=")
    value, length = json.JSONDecoder().raw_decode(html[start:])
    return value, start, start + length


def publish(repo, receipts):
    result = repo / "result"
    history = result / "history/issue16-before"
    history.mkdir(parents=True, exist_ok=True)
    names = [
        "DeepSeek-V4.1-PPU17-tile-optimization.json",
        "DeepSeek-V4.1-PPU15-tile-time-comparison.json",
        "DeepSeek-V4.1-PPU15-tile-time-comparison.html",
        "DeepSeek-V4.1-PPU17-tile-time-comparison.html",
    ]
    for name in names:
        target = history / (name + ".gz")
        if not target.exists():
            target.write_bytes(gzip.compress((result / name).read_bytes(), mtime=0))

    def original(name):
        return gzip.decompress((history / (name + ".gz")).read_bytes()).decode("utf-8-sig")

    old = json.loads(original(names[0]))
    run = read(receipts / "summary.json")
    rows = {r["name"]: r for r in run["results"]}
    if set(rows) != {r["name"] for r in old["rows"]} or any(r["status"] != "complete" for r in rows.values()):
        raise ValueError("All historical cases must complete before publishing")
    for r in rows.values():
        replay = read(receipts / "runs" / r["name"] / "recheck.json")
        if not r["recheck_equal"] or abs(replay["microseconds"] - r["best_us"]) > 1e-9:
            raise ValueError(f"{r['name']}: independent winner replay differs")
        if "pack" in r["mode"] and r["origin"] != "source":
            raise ValueError("Unproved DSL packing cannot be published as a winner")
    location = receipts.relative_to(repo).as_posix()
    note = (
        "ISSUE 16：按下层 IR 的实际归约执行组修正基线；无新编译布局证据的 DSL pack* 候选不参与选优。"
        "优化降幅相对修正后的 1.7 基线计算。历史 1.5/1.7 预测和实测保留，历史预测比不代表修正后跨设备比较。"
        "源码候选使用各自冻结的编译 bundle；DSL 搬运路径候选仅表示模型方案。未提供 PPU 1.7 实机/PASM 验证。"
        "流水链接仍为原版本历史图，不对应本次修正基线。"
    )
    optimization = dict(
        schema="gtsim.ppu17.optimization-summary.v1",
        metadata=dict(
            issue=16,
            cases=len(rows),
            planned=len(rows),
            pending=[],
            improved=sum(r["best_us"] < r["baseline_us"] for r in rows.values()),
            winners_rechecked=len(rows),
            profile_sha256=old["metadata"]["profile_sha256"],
            candidate_statuses=dict(Counter(v["status"] for r in rows.values() for v in r["variants"])),
            source_report=location + "/summary.json",
            provenance=location + "/provenance.json",
            historical_summary="result/history/issue16-before/" + names[0] + ".gz",
            historical_commit="ee1e9be",
            scope_note=note,
        ),
        rows=[],
    )
    for before in old["rows"]:
        r = rows[before["name"]]
        optimization["rows"].append(
            dict(
                name=r["name"],
                family=before["family"],
                shapes=before["shapes"],
                baseline_us=r["baseline_us"],
                best_us=r["best_us"],
                mode=r["mode"],
                origin=r["origin"],
                saving_percent=r["saving_percent"],
                speedup=r["baseline_us"] / r["best_us"],
                historical_baseline_us=r["historical_baseline_us"],
                historical_best_us=r["historical_best_us"],
                baseline_correction_percent=100 * (1 - r["baseline_us"] / r["historical_baseline_us"]),
                evidence=f"{location}/runs/{r['name']}/result.json",
                recheck_equal=True,
            )
        )
    save(result / names[0], optimization)
    data = json.loads(original(names[1]))
    before_hardware = {c["name"]: copy.deepcopy(c.get("hardware")) for c in data["cases"]}
    for c in data["cases"]:
        if c["name"] not in rows:
            continue
        r = rows[c["name"]]
        c.update(
            ppu17_corrected_baseline_us=r["baseline_us"],
            ppu17_optimized_us=r["best_us"],
            optimization17_reduction_pct=r["saving_percent"],
            optimization17_mode=r["origin"] + " / " + r["mode"],
            optimization17_evidence=f"{location}/runs/{r['name']}/result.json",
        )
    if before_hardware != {c["name"]: c.get("hardware") for c in data["cases"]}:
        raise AssertionError("Hardware measurements changed")
    data.update(issue16_note=note, scenario_note=note,
                optimization17_metadata=dict(optimization["metadata"], source_file=names[0]))
    save(result / names[1], data)
    html = original(names[2])
    html = re.sub(r'<p class="intro">.*?</p>', '<p class="intro">' + note + "</p>", html, count=1, flags=re.S)
    html = html.replace("1.5 预测 / µs", "1.5 历史预测 / µs")
    html = html.replace("1.7 预测 / µs", "1.7 历史预测 / µs")
    html = html.replace("1.7 预测提升", "历史 1.7 / 1.5 比较")
    html = html.replace(
        '<th class="num">1.7 优化后 / µs</th>',
        '<th class="num">1.7 修正基线 / µs</th><th class="num">1.7 复核后最优 / µs</th>',
    )
    marker = '<td class="num value" title="${esc(c.optimization17_mode'
    if marker not in html:
        raise ValueError("Unrecognized historical comparison template")
    html = html.replace(
        marker,
        "<td class=\"num value\">${c.ppu17_corrected_baseline_us==null?'—':fmt(c.ppu17_corrected_baseline_us)}</td>\n "
        + marker,
    )
    html = html.replace("较原 1.7 −", "较修正基线 −")
    for index in (2, 3):
        selected = copy.deepcopy(data)
        if index == 3:
            selected["cases"] = [c for c in selected["cases"] if c["name"] in rows]
            selected["intro_note"] = f"{len(selected['cases'])} 个 TileLang 用例 · ISSUE 16 复核结果"
        _, start, end = embedded(html)
        rendered = html[:start] + json.dumps(selected, ensure_ascii=False, separators=(",", ":")) + html[end:]
        parsed, _, _ = embedded(rendered)
        assert parsed == selected
        (result / names[index]).write_text(rendered, encoding="utf-8")
    update_comparisons(result)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in history.glob("*.gz")}
    save(history / "manifest.json", dict(issue=16, files=manifest, hardware_unchanged=True))
    print(f"Published {len(rows)} corrected cases; preserved {len(before_hardware)} hardware records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--receipts", type=Path, required=True)
    args = parser.parse_args()
    publish(args.repo.resolve(), args.receipts.resolve())
