# ISSUE 16：对齐 TIR 归约执行分组与 Tile DSL 的 SHFL 计费

日期：2026-12-03。状态：已修复并完成全量复核。优先级：P1，影响归约成本及寻优收益的可信归因。

## 1. 问题与范围

在检查 PPU 1.7 寻优结果 `sinkhorn_t256` 时发现：原始 Tile DSL 按独立的逻辑归约输出拆分区域，并对每个区域重复补入、取整计算 SHFL 服务量，没有完整保留 device TIR 中多个归约组共享同一组 warp 指令的关系。

数学上的归约输入、输出及依赖可以保持正确，但这不代表物理执行分组和资源计费也已对齐。随后进行的 DSL `pack` 变换改变了取整边界，产生明显的预测降幅；不能将这部分下降直接解释为原编译器没有实现、而寻优新创造的并行能力。

本 Issue 直接证据来自 `tuning/ppu17-expanded-20261203/` 中冻结的 adaptor、引擎、编译包和回执，已归档于提交 `ee1e9be`。引擎来源见该目录 `provenance.json`，对应 `e6a53c6`。开发分支应对照当前实现复核，不以本 Issue 的旧行号认定其他版本必然存在同一缺陷。

目标是通用修复语义归约到物理通信的映射，保持 Tile 粒度建模；不要求恢复成逐线程、逐 warp 的完整仿真。不能只为 Sinkhorn、`hc=4` 或某个 region 名增加特判。

## 2. 编译器与证据阶段

这里的编译器是平头哥 [tilelang-for-sail](https://github.com/t-head/tilelang-for-sail)，不是 SDK 最终生成 PASM 的后端编译器。

- 归档编译器提交：`cd65f13dbffffef1d72fed6620c74886cb1ab877`。
- 编译目标：`ppu_15`；本轮预测使用 PPU 1.7 profile，并非使用了 PPU 1.7 实卡或专用编译器。
- bundle 保存了 semantic、materialized、tile_lowered、device 四份 IR，以及编译 pass、关键编译器文件哈希。
- 直接检查的是完成布局推导、算子降级和线程归约降级后的 device TIR，以及 PPU 的 `src/tl_templates/ppu/reduce.h` 归约模板。
- 本轮没有最终 PASM 的执行数量对账。因此不能把下述 DSL 取整演示直接当作最终机器指令数量，也不能未经核对就指定修复后的精确时间。

输入证据：[归档 bundle](../../tuning/ppu17-expanded-20261203/inputs/sinkhorn_t256/bundle.json.gz)、[用例定义](../../tuning/ppu17-expanded-20261203/inputs/sinkhorn_t256/case.json)。

## 3. 最小实际案例：Sinkhorn 的四行/四列归约

`hc_split_sinkhorn_kernel`，`n=256`、`hc=4`、`sinkhorn_iters=20`、FP32，grid 为 256 个 CTA，每 CTA 64 个线程、96 B TSM。每个 CTA 处理一个 4×4 矩阵，先初始化、做行 softmax 和列归一化，再执行 19 轮行/列归一化。另有 pre/post 输出。

原始 device TIR 的关键调用为：

```text
threadIdx.x = 0..63
comb_frag[0] <- input[threadIdx.x % 16]

行最大值：AllReduce<MaxOp, 4, 1, 0>::run(...)
行求和：  AllReduce<SumOp, 4, 1, 0>::run(...)
列求和：  AllReduce<SumOp, 16, 4, 0>::run(...)
```

归约模板按 XOR 距离递归：行归约为距离 2、1；列归约为距离 8、4。不同逻辑归约组可以由同一 warp 的相应 shuffle 指令同时处理。**原 device TIR 已具有分组并行归约，这是已确认事实。** 不能把上述调用理解为每个逻辑行/列都重新发出一套独立 warp 指令。

还必须保留一个细节：该 IR 启用 64 个线程，`tx % 16` 让矩阵数据在参与线程间重复承载，最终 comb 写回仅由 `tx // 16 == 0` 的线程执行。修复时需要明确有效值、重复副本、实际参与 warp 和掩码的映射，不能只看到 16 个有效矩阵元素，就断定只需要为 16 个参与线程计费。

## 4. 原 DSL 在哪里丢失分组关系

冻结代码中的关键链路：

1. [`TileExtractor.reduction`](../../tuning/ppu17-expanded-20261203/engine/scripts/gtsim_region_tile.py:662) 对 `range(outputs)` 逐个逻辑输出建 region。
2. 每个输出调用 `reduction_communication(operations, physical, [op], 1)`。
3. [`reduction_communication`](../../tuning/ppu17-expanded-20261203/engine/scripts/gtsim_region_tile.py:722) 根据 `span/stride` 生成 shuffle 阶段，各阶段的 `elements=span*rows`，当前逐行调用的 `rows=1`。
4. [`gtsim_region_model.py`](../../tuning/ppu17-expanded-20261203/engine/scripts/gtsim_region_model.py:372) 独立计算每个 vector operation 的 `executed=ceil(elements/grain)*grain`，再按 `executed/rate` 收费。
5. 该 profile 的 FP32 SHFL 配置为 `rate=32`、`grain=32`。取整本身不是本 Issue 要删除的逻辑；问题是取整对象没有对齐物理执行组。

例如，一次四行归约中的某一级 shuffle，在原 DSL 中是四个各含 4 元素的操作；打包变换则将它们改成一个含 16 元素的操作：

```text
原 DSL：4 × ceil(4 / 32) × 32 = 128 个计费元素
打包后：    ceil(16 / 32) × 32 =  32 个计费元素
```

这是已观察到的 DSL 计费差异，**不是已经证明正确的物理工作量公式**。打包后也必须接受参与线程与 warp 映射检查，不能把它直接设成修复金标准。

原基线见 [base.region.json.gz](../../tuning/ppu17-expanded-20261203/runs/sinkhorn_t256/base.region.json.gz)。打包记录见 [transformation-proof.json.gz](../../tuning/ppu17-expanded-20261203/runs/sinkhorn_t256/candidates/async+pack16/transformation-proof.json.gz)。其中四行组包括 `r4..r7`、`r9..r12`、`r19..r22`，四列组包括 `r14..r17`、`r24..r27`。

## 5. 已有结果与影响

相同 profile、完整 grid、冷缓存、相同输入下：

| 方案 | 预测时间 / μs | 相对原基线下降 |
|---|---:|---:|
| 原始 DSL | 2.821821 | — |
| 仅 async 路径 | 2.815091 | 0.24% |
| 仅独立归约打包 | 2.032061 | 27.99% |
| async + 打包 | 2.025330 | 28.23% |

`pack16` 是候选上限名，本例实际只合并四个独立归约组；`pack4/pack16/pack64` 得到相同 DSL。不是把四行合成一个数学归约。

- 每 CTA 的累计 SHFL 服务需求：328 → 122 cycles。这是资源工作量，不是 CTA 的端到端延迟。
- 全 grid 的 VALU/SIMD 服务需求保持约 42680.858 cycles，SFU、有效 FLOP、逻辑读写量不变。
- HBM 读量均为 52224 B（51 KiB），CTA 数、20 轮算法迭代和分配容量均未改变。
- async 只修改输入到 TSM 的模拟读取路径，减少 KVD 服务，没有证明该路径贡献了主要收益。

因此，28.23% 的主要来源是归约通信的分组与取整变化。结构检查及独立复跑一致，能够说明候选可回放且计时稳定，**不能证明原基线已经对齐真实线程映射，也不能证明该变化是一项新增源码优化**。

已发布结果应保留为历史证据。此例及相同机制的 `pack*` 候选需要标记为待复核；不把所有 49 项优化一概判无效。其他源码分块、CTA 调度等候选应按自己的变换证据分别检查。

## 6. 通用修复要求

### 6.1 从下层 IR 提取执行组，而不只提取 span/stride

至少能够表达或推导：归约 origin/调用点、迭代实例、参与线程范围和静态掩码、warp/subgroup 映射、组内交换距离、同一通信阶段覆盖哪些逻辑输出、重复承载值的线程及实际写回者。

语义 IR 保留算法、归约轴和输出依赖；下层 IR 补充通信执行组。同一物理通信阶段的服务量只计一次，供其覆盖的各逻辑输出依赖，不按输出数重复补入整套通信。

不能简单将所有独立归约合并取整。不同调用点、不同迭代、不同 warp 或不能共同发出的操作，不能仅因不存在 RAW/WAR/WAW 就认定能共享一次指令服务。

### 6.2 保持 Tile 建模，不引入不必要的细粒度节点

可使用归约执行组、分组通信阶段及输出映射等聚合元数据，把物理服务计费与逻辑输出依赖区分开。无需为每个 lane 建 DAG 节点，也不能用扩大 region 来抹掉算法边界、循环携带依赖和真实同步。

跨 warp 的归约继续计入实际 TSM 通信、屏障及 workspace 复用；不能因为同 warp 打包可行，就把跨 warp 通信一起消去。

### 6.3 同时收紧寻优变换的验收

[`transforms.py::pack_rows`](../../tuning/ppu17-expanded-20261203/transforms.py:35) 当前主要证明地址独立、算术不变和内部依赖保持，再放大 `elements` 合并计费。这不足以证明新的参与线程排布能由编译器实现，也不足以证明原实现未采用相同排布。

- 若变换只是恢复下层 IR 已有的分组，应归入 adaptor 基线修复，不能作为新调度收益重复统计。
- 若确实改变线程/值布局，应提供新的源码或可验证布局描述，重新导出对应下层 IR，检查分组、掩码、结果位置、精度和依赖。
- 不能通过直接降低 SHFL rate/grain、乘经验系数，或按算子名称修补时间。
- 无法证明映射时明确标注该候选未完成核验，不把纯粹合并元素数得到的更低时间自动选为最优。

## 7. 验收与结果更新

- [x] 用冻结的 Sinkhorn bundle 复现上述原始 DSL、候选 DSL 和服务量差异，保留已有历史回执。
- [x] 对每个归约 origin 给出逻辑输出 → lane/warp/subgroup → 通信阶段的对账，覆盖本例 64 线程、重复数据副本及写回掩码；明确最终选择的计费口径。
- [x] 原始 DSL 与原始下层 IR 的通信执行组一致。仅改变 DSL 的语法拆分/合并、未改变执行映射时，资源服务量不应变化；端到端时间比较还须保持相同依赖与就绪条件。
- [x] 覆盖行/列 sum、max、min，多组短归约、满 warp 归约、多 warp 归约、不同 stride、尾块和静态掩码；覆盖同一 warp 多组与不同 warp 多组两种相反情况。
- [x] 检查非归约向量打包：只有证明共享同一执行粒度的操作才能共同取整，不能把独立性当作充分条件。
- [x] 数值检查保留每个输出及原归约顺序，覆盖 dtype、舍入、边界；资源检查独立于数值正确性和最终时间是否接近实机。
- [x] 对源码/布局确实改变的优化候选重新导出 IR，对比新旧通信分组；必要时以 SDK 生成的 PASM 补充最终指令证据，不能将 device TIR 冒充 PASM。执行范围说明：本轮未新增源码/布局变换，复用并核验冻结归档中各候选已单独编译导出的 IR，重新提取执行组；没有进行 SDK/PASM 验证。
- [x] 修复后重新生成原始基线，再复查本轮所有 `pack4/pack16/pack64` 及其组合候选。将基线建模修正和真正的调度变化分别记录，重新选优并复跑赢家。
- [x] 更新寻优报告及 `result/DeepSeek-V4.1-PPU17-tile-optimization.json`、联合耗时表；保留原回执及修复版本对应关系。未受影响的实测数据不变。

本 Issue 的关闭条件是分组映射、服务量与依赖的通用一致性通过验收，不是将 Sinkhorn 的预测时间调到某一个目标值。

## 8. 修复实现与回执

实现见 `scripts/gtsim_reduction_groups.py`、`TileExtractor.group_communication` 和
`gtsim_region_model.operation` 的 `rounding_groups`。归约执行组保存在 DSL 的
`analysis.reduction_execution_groups`，包含 origin、调用位置、迭代、参与线程、输出映射和通信参数。
克隆语句按实际出现位置保留控制路径，不能把共享 IR 节点对象当作同一次执行。

冻结 Sinkhorn 的四项历史时间已复现；修正后每 CTA SHFL 为 164 cycles，
完整 grid 基线约 2.086988 μs，仅 async 路径约 2.080257 μs。
当前 CLI 的 Python 缓存后端与远程原生缓存后端基线一致。
这些数值是证据导出后的结果，不是用于调参的目标。

验证方法、范围与复跑命令见 [本轮复核说明](../../tuning/issue16-revalidation/README.md)。
专项测试见 `tests/region_reduction_groups.py`；真实编译样本及合成测试的区别见
[样本说明](../../tests/data/tile_bundles/issue16/README.md)。

最终结果：49/49 个用例完成复核，49 个赢家独立冷缓存复跑一致；129 条基线/源码候选
构图验证记录对应 124 个不同的 bundle 哈希。27 个基线预测发生修正，22 个 GEMM 基线保持一致。
245 个无新执行布局证据的 DSL `pack*` 及组合候选退出选优，保留为未核验记录；
17 个历史已拒绝候选保持原拒绝状态。59 份冻结候选回执通过执行图、顺序、实现与配置核对，
并补查每个操作的服务量、延迟、依赖和访存；没有只按总工作量相同就复用时间。

复核总表见 [summary.json](../../tuning/issue16-revalidation/summary.json)，
源码分组对照见 [source-grouping-comparisons.json](../../tuning/issue16-revalidation/source-grouping-comparisons.json)。
每个对照链接到代表性域的完整 origin/输出/线程映射，全部域的计时与工作量另由完整网格回放验证。
联合表单列历史预测、修正基线和复核后最优；85 条实测记录与历史预测字段保持不变。
