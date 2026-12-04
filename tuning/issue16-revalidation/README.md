# ISSUE 16：归约执行组修复与寻优复核

本轮修复针对语义 tile 归约与 device IR 通信执行组之间的映射，不改变硬件算力、带宽、
SHFL rate/grain 或算法迭代次数，也不生成逐 lane/warp DAG。

已完成 49/49 个用例复核与 49 个赢家的独立冷缓存复跑。129 条基线/源码候选验证记录
对应 124 个不同的 bundle 哈希；27 个基线预测被修正，22 个 GEMM 基线保持一致。
候选清单中的 245 项 DSL `pack*` 及组合标记为未核验，17 项历史拒绝记录保留。
最终赢家中 30 项来自源码候选，其余来自模型搬运路径候选。

## 实现与计费

`scripts/gtsim_reduction_groups.py` 使用 origin 关联、输出 Fragment 的线程/寄存器映射、
AllReduce 调用位置、内部迭代实例和静态参与掩码，确定各通信阶段覆盖的逻辑输出。
同一 warp 的一次调用可以覆盖多个短归约，重复副本仍按实际参与线程计费。
不同 warp、调用点和迭代不能只因数据独立而共享取整。IR 对象共享不等于调用位置相同。

输出算术与读写范围保持原语义；共享通信阶段只计一次，其完成成为所覆盖输出的依赖。
跨 warp 的共享存储阶段仍保留 TSM 字节、前后同步边界和 workspace 复用依赖。
basic 模型的 barrier 不额外增加未经标定的 latency，仍保留先后关系。

新字段 `rounding_groups` 保留真实执行组的边界：
`service = sum(ceil(group / grain) * grain) / rate`。
语法上合并操作时保留各组，不能把 `[4, 12]` 改成 `[16]` 来制造收益。
只有下层 IR 或重新编译后的布局能证明共享执行组时，才能采用不同分组。

## Sinkhorn 对账

冻结样本为 `sinkhorn_t256`，每 CTA 64 线程处理一个 4×4 FP32 矩阵，20 次算法迭代。
输入 Fragment 将 16 个元素重复承载四份；每个逻辑行/列输出由 16 个线程承载。
行归约 XOR 距离为 2、1；列归约为 8、4；每级都由两个 warp 执行。
初始化包含行 max、行 sum、列 sum，后续 19 轮各有行 sum、列 sum：
`(3 + 19 * 2) * 2 stages * 2 warps = 164 SHFL cycles / CTA`。
最终矩阵写回掩码为 `threadIdx.x // 16 == 0`，只有前 16 个线程写回；这不减少之前的参与线程。

| 口径 | 完整 grid 预测 / μs | 每 CTA SHFL 服务 / cycles |
|---|---:|---:|
| 历史基线 | 2.821821 | 328 |
| 历史仅 async | 2.815091 | 328 |
| 历史 pack16（实际合并四组） | 2.032061 | 122 |
| 历史 async+pack16 | 2.025330 | 122 |
| 修正基线 | 2.086988 | 164 |
| 修正基线上的 async 路径候选 | 2.080257 | 164 |

上述历史四项由 `replay_history.py` 使用归档引擎重新完整回放，时间与 memory_stats 均对齐原回执。
修正基线另用当前 CLI 的 Python 缓存后端完整回放，结果也为约 2.086988 μs。
全 grid 有效 FLOP 为 475136、输入读取 52224 B、逻辑写入 24576 B；
VALU/SIMD 服务为 42680.858238 cycles，保持不变。
旧的约 28% 下降不能作为新增调度收益保留；修正基线与 async 候选之间仅约 0.32%。

## 证据与复跑

历史资料仍保留在提交 `ee1e9be` 的 `tuning/ppu17-expanded-20261203`，未修改旧 DSL/回执。
编译器 tilelang-for-sail 提交为 `cd65f13dbffffef1d72fed6620c74886cb1ab877`，目标 `ppu_15`；
本轮时间使用冻结 PPU 1.7 profile，SHA256：
`03feb8bb40b88386e1119ef8b6565d1f9ec929677eb9f95210a148ce3383c78a`。
这不是 PPU 1.7 实机测量，也没有 SDK 最终 PASM 数量证据。

```sh
python scripts/revalidate_issue16.py --archive /path/to/ppu17-expanded-20261203 \
  --output /path/to/revalidation --audit-only --workers 4
# 原生缓存库及冻结依赖需使用对应平台版本；完整回放不采样 CTA。
python scripts/revalidate_issue16.py --archive /path/to/ppu17-expanded-20261203 \
  --output /path/to/revalidation --workers 12 --reuse-identical-frozen
python scripts/report_issue16.py --receipts tuning/issue16-revalidation
```

`compile-audit.json` 检查基线及各源码候选的全部特化域，候选使用各自冻结的编译 bundle 和数值证据。
独立 `--audit-only` 是可选检查；本轮最终 `compile-audit.json` 汇集完整回放前的构图验证，避免再次重复构图。
本轮没有修改候选源码或布局，因此复用可核验的已导出 IR，而不声称新编译了一套优化源码。
`summary.json`/`runs/*/result.json` 记录候选状态、重新选优与独立赢家复跑。
无新布局证据的所有 DSL `pack4/16/64` 及组合均标记 `unverified_execution_mapping`；
此规则同时适用于归约和普通向量区域。源码分块、CTA 顺序及纯搬运路径候选分别复核。

完全相同执行图的候选允许复用冻结回执，但必须核对执行图（含依赖/就绪条件）、CTA 顺序、
资源需求、配置、缓存库以及运行器代码；不能只凭总 FLOP 或最终时间相同。
`--verify-existing` 也必须用最终 adaptor 重构执行图后才复用本轮早先完成的回放。
新赢家仍有完整网格独立复跑记录。共享模板家族只在全部叶子都完成分析后报告覆盖。

Attention 的已验证域划分由 `prepare_domains.py` 并行重建，每份叶子都由修复后的 adaptor
重新生成并检查；只复用域边界，不复用旧执行图。`prepare_replays.py` 并行执行相互独立的
完整网格候选。协调器只接收签名一致的回执：签名覆盖全部叶子执行图、域、CTA 顺序、
配置、资源需求和实现模块哈希；选优后仍额外进行一次新的冷缓存赢家回放。
`prepared_replay_wall_seconds` 保留并行回放自身的实际耗时，不能把回执校验耗时当作仿真耗时。

`source-grouping-comparisons.json` 汇集 80 条源码候选与修正基线的 SHFL 服务量及编译包对照，
各自的 `reduction-mapping.json.gz` 给出代表性域内全部 origin 的输出/线程/warp 映射。
代表性映射不是 CTA 采样计时：完整域覆盖见 `compile-audit.json`，全部叶子哈希见
`execution-artifacts.json`。59 份冻结回执额外通过逐操作服务、延迟、依赖及访存成本等价检查，
详见 `cost-equivalence.json`。

联合耗时表分别展示历史预测、修正基线和复核后最优。优化降幅以修正基线为分母。
旧 HTML/JSON 保存于 `result/history/issue16-before`；用户实测数据不变。
旧流水图仍为历史版本，本轮没有把其时间线冒充修正后的 trace。

## 测试与边界

`tests/region_reduction_groups.py` 使用八份实际编译的隔离样本和冻结 Sinkhorn bundle，
覆盖行/列 sum/max/min、短归约共享 warp、独立满 warp、跨 warp、stride、尾块、
静态参与掩码、重复副本和最终写回者。数值检查按原 XOR 树和 FP32/FP16/BF16 逐级舍入，
包含抵消与不可精确表示的小值；它不是 PPU 实机 kernel 执行。
静态掩码边界另用明确标记的合成 IR 测试；不把合成 IR 当作编译器输出。

对无法静态证明的动态 mask、随 CTA/外层迭代变化的布局、表达式内条件 collective，
目前明确拒绝并给出原因。Fragment 枚举有界，且只生成分组元数据；不创建 lane DAG。
本轮解决的是映射与计费一致性，不声称完成所有 SDK 指令行为或实机精度校准。

本机 Python 回归共 186 项：184 项通过，2 项因未提供可选原生缓存库而跳过；
远程完整回放使用归档原生缓存库。专项 14 项全部通过。记录见 `verification.json`。
联合 HTML 的嵌入数据、85/49 行渲染、筛选及 Sinkhorn 新数值均通过脚本检查；
85 条硬件数据、硬件元数据和历史预测字段逐项保持一致。
