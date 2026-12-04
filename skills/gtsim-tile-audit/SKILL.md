---
name: gtsim-tile-audit
description: 核对 TileLang 算子的归档实现、device TIR 和 GTSim tile region DSL，并验证调度变换的语义。
---

沿用 TileSim 的 tilelang_accuracy_validation 中“case → 拓扑 → 工作量 → 数据量 → 依赖 → 时间”的核对顺序。GTSim 的 region 记录地址与服务量，无法仅凭 validated 或时间接近实机证明数值一致。

1. 从 case.json、compile.json、inputs、source 和 ir/*.input.tir 确认实际入口、实参、轴顺序、dtype、累加精度、边界、子核及输出。源码里的默认 tile 可能不同于归档调用。核对 lowered TIR 的线程绑定、写回和同步。
2. 用 scripts/gtsim_region.py 对归档 ir/*.json.gz 传入同一 --inputs 和必要的 --kernel，指定 --model basic --validate-only --emit-region 和 --report。检查完整 grid、CTA 数、分域与输入哈希；出现 unsupported 时记录具体子核及原因。多子核需要逐一验证。
3. 从 TileLang 循环独立推导有效输出域、矩阵乘 FLOP、每个输入/输出的逻辑字节。检查 DSL 的 iterations、chunks、lanes、repeat、cube fragments 及实际地址并集。区分逻辑流量、重复读和缓存下层流量。核对 phase、RAW/WAR/WAW、async wait 与缓冲区生命周期。
4. 针对候选给出逐项等价依据。CTA 重排需证明坐标双射、输出唯一写者、输入只读、无跨 CTA 依赖；split-K 原子累加等场景另查浮点次序。算术/布局变更需用能执行数值的实现对照参考，覆盖尾块、mask 和 dtype 舍入，记录容差。分别标明结构证明、数值实测和未验证项目。

## tile_1203 frontend review
For semantic bundles, record the factory, arguments, bindings, exported IR and profile. Inspect thread-conditional producers and consumers for an explicit dependency. Check Bind expressions mixing logical axes and thread axes across all participating lanes. Compare branch coverage, address sets and reduction order before accepting any schedule. Record full launch timing separately from isolated CTA traces and stage estimates.
## 按 TileSim 的 L0–L6 逐级核验

依据 tilesim/tilesim 的 docs/skills/tilelang_accuracy_validation/SKILL.md。沿用该流程中 case、tiling、拓扑、工作量、数据量、依赖、时间的顺序。以下证据来自 PPU 的 semantic bundle、device TIR、tile DSL 和 basic 模型；单独记录真实芯片的测量条件。

| 层 | 操作与证据 | 不一致如何处理 |
|---|---|---|
| L0 入口与输入 | 对齐 Python factory、实际调用参数、kernel 名、布局/stride、dtype、累加类型、所有子核、初始输出和整数控制输入。核对 bundle 的 semantic/physical 映射标识与文件哈希 | 同名不同 shape、路由或窗口分开建行；缺失实参标出影响的访问与子核 |
| L1 分块 | 从源循环写出 M/N/K、head 分组、tile 尺寸、内部片段、尾块 predicate。区分有效输出、执行的对齐行和分配容量 | 有意改变 tile 时检查原与新分块的有效域并集，允许 padding 工作改变，记录原因 |
| L2 拓扑 | 推导 grid、CTA 数与映射。对每个物理 CTA 解出逻辑坐标，检查覆盖、重复和越界。检查多 kernel 聚合范围和跨 CTA 通信 | 输出唯一写者可重排；有原子、共享状态或先后依赖时另查冲突与归约顺序 |
| L3 运算 | 从有效循环独立计算 GEMM 的 2MNK、mask 后活动 K 块、向量元素、归约次数。分别核对 useful、executed 与填充开销 | 查 loop trip count、chunk、repeat、lanes、分组和被裁剪分支。不同 tile 的执行量可以不同，需解释差额 |
| L4 地址与流量 | 展开源的基址、stride、逻辑坐标和 dtype 字节数。取首块、跨行块、尾块和非对齐块，核对每个 buffer 的读写区间及全体输出并集 | 分清逻辑字节、重复请求、每层缓存流量；服务端流量不能证明逻辑地址正确 |
| L5 依赖 | 从每个输出反查其最后一个写者及所有生产者，检查 RAW/WAR/WAW、barrier、async wait、双槽复用和循环携带边；对原子核验证目标初始化 | 检查 issue 015 中线程条件生产值与混合 Bind 轴。必须验证活动线程及掩码覆盖；模板中出现 predecessor 不能单独证明覆盖充分 |
| L6 时间 | 在相同 profile、输入及冷缓存下回放完整网格。核对 cycles/频率、每个子核与总耗时，并用同采样点流水解释异常 | 实机还有下发等成本，缺参数、缺子核及仅有单 CTA 时分别标注。禁止把时间接近当作数值证明 |

### 独立数值验证

根据原算子定义实现参考计算，候选端按 DSL 的实际地址和写回顺序执行。固定随机种子，并使用能区分错位和广播错误的输入。整数/索引与要求精确的格式检查逐元素相等；浮点在运行前规定 dtype、舍入位置、rtol 和 atol，记录最大绝对误差、比较元素数及超差位置。对注意力保留 mask、在线归一化与概率转换，反向分别比较 dQ/dK/dV。MoE 对齐专家计数、有效行、padding、gate、up、down 和权重。检查零活动块、尾块和跨分组边界。结构证明仅适用于证明涉及的变换；性能型 DSL 缺少数值执行时须说明采用的数值重建及未覆盖路径。

### 在 tile_1203 中执行与归档

1. 对 tests/data/tile_bundles/coverage/cases.json 中的指定 factory 读取匹配 bundle 和 inputs.json 对应键。运行 python tuning_tile_1203/ppu15-1203/audit_bundles.py，检查 evidence/bundles.json 中 grid 与前端诊断。测试夹具的单 CTA 覆盖说明不能充当算子总耗时。
2. 对实际的 device TIR 使用 python scripts/gtsim_region.py INPUT --model basic --inputs BINDINGS --kernel ENTRY --validate-only --emit-region REGION --report CHECK。没有动态绑定时省略 inputs。检查输出 schema、launch、各 phase 和模板，再去掉 validate-only 回放。若有多个设备入口，分别检查。
3. 依据变换选择 check_forward.py、check_backward.py、check_moe.py 或 check_decode.py。前两者接受输出 JSON 路径，后两者输出 JSON 到标准输出。记录完整形状、dtype、数值阈值和执行环境。对显式服务估计标明算术、地址或缓存的代理项。
4. 每个 case 记录 L0–L6 各层结论、证据路径、例外、当前提交/DSL 哈希及数值对照结果。分类为数值已验、结构已验、代理估计、失败或缺项。发现输出域遗漏、未初始化读取或缺少依赖时隔离该候选。报告应让读者能够从表格单元格回溯到候选、输入与回执。

参考源：https://github.com/tilesim/tilesim/blob/master/docs/skills/tilelang_accuracy_validation/SKILL.md



## 工具入口与每轮复盘

开始前读取 [调优和审计工具索引](references/tuning-tools.md)，按算子契约选择入口。复用脚本时先核对其固定形状、布局、输入来源和上游引擎，迁移到新的 batch 必须替换实际绑定并重新核验。

每轮结束后，把有效候选、无收益候选、失败原因、正确性边界和可复现命令更新到本技能的 references/batch-20261203.md，并在后续轮次追加对应日期的回执索引。用完整网格的运行结果更新结论。每项保存输入与 DSL 哈希、有效 profile、所有候选及选择依据。

对于长时间运行，使用可恢复的后台进程并保存 stdout、stderr、进度和完成回执。仅在计时结果文件完整且通过审计后标为完成。非均匀 family 逐个保存分域 DSL，验证分区覆盖和唯一输出写者。允许对宿主编译或缓存数据结构加速，采用前以参考实现核对周期与流量。宿主耗时与 PPU 模拟耗时分别记录。
