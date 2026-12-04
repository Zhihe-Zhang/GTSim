---
name: gtsim-ppu15-tune
description: 在固定 PPU1.5 basic 模型和算子契约下，根据 tile 资源竞争选择并回放 GTSim DSL 调度候选。
---

先按同目录的 ../gtsim-tile-audit/SKILL.md 提取基线。保存输入、profile 哈希、Git 提交和完整子核列表。在新目录生成候选，使用同一冷缓存起点、完整 grid、输入与频率，比较报告的 microseconds 和 cycles。

依据 docs/tile-basic-model.md、configs/ppu15/device.cfg 和报告 effective_parameters 定位限制。区分全片 HBM/LLC、每 CE 的 L2 和方向带宽、每 CU 的 KVD/TSM、Cube、SIMD、SFU 和 SHFL。按资源工作量、缓存流量及局部 trace 选择下一项实验。峰值、延迟和校准参数固定。

* 同一输入被多个 CTA 读取时，试相邻 CTA 的坐标次序，核对全片与 CE 的流量、并发争用和最后一批 CTA。可在仓库根目录运行 python tuning_tile_1203/ppu15-1203/semantic_mha.py 已存在的输出目录，对 BHSD 和 BSHD 枚举 panel。
* 计算或搬运分段时，追溯 producer/consumer 与覆盖边。引入预取需保留真实异步完成点并计入槽位、TSM、寄存器及驻留开销。不同资源的服务量可重叠，避免直接相加解释关键路径。
* 对 tile 形状或融合候选，检查边缘、Cube padding、向量 grain、精度转换和跨块归约。把每项变化与一个可检验的瓶颈联系起来，再组合有效变化。

逐轮记录全部候选、完整仿真耗时、最佳参数及结构审计。并列时保留原调度。原始实机时间仅作背景，算子实机加速需要对优化实现重新测量。

## tile_1203 frontend review
For semantic bundles, record the factory, arguments, bindings, exported IR and profile. Inspect thread-conditional producers and consumers for an explicit dependency. Check Bind expressions mixing logical axes and thread axes across all participating lanes. Compare branch coverage, address sets and reduction order before accepting any schedule. Record full launch timing separately from isolated CTA traces and stage estimates.

## 一轮寻优怎样执行

参考 AKO4ALL NPU 源码优化流程中的候选冻结、单因素实验、组件采集、回退与最佳方案复核。此处实际修改的是 tile region 或生成该 region 的脚本；PPU 的服务回执替代该流程中的 msprof 组件记录。执行以下各步。

1. **冻结工作负载。** 从归档 case 读取实际 factory、静态参数、动态整数绑定、掩码、专家路由和子核执行顺序。记录提交、未提交补丁、bundle/输入文件 SHA-256、profile、缓存起点、设备频率、后端及是否计入 launch。对照与候选使用相同输入对象。对 synthetic routing 同时记录 seed 和专家直方图，缺少原路由时把硬件对照标为不同输入。
2. **测量本轮起点。** 用原 DSL 跑一次完整 grid；保存 cycles、microseconds、有效与填充工作量、资源服务量、grid 和实际执行的 DSL。多子核逐个回放，记录每段初始缓存状态与求和顺序。历史表、当前控制、当前选用方案分别入列。未完成的子核不能贡献一个零值。
3. **选择瓶颈证据。** 先看完整 launch 的长尾和 CTA 调度，再看典型、尾块及热点 CTA 的资源忙区间。并发服务的持续时间按区间并集计算。用下表形成一条可被后续回执否定的假设，优先试单个调度因素。
4. **冻结并验证候选。** 将候选放到独立目录，记录父候选、变更参数、生成命令、DSL 哈希。代码生成后再取哈希。运行相邻的 gtsim-tile-audit，逐一检查变动的维度；依赖或地址错误先修复，再比较速度。校准、频率、缓存容量及服务上限与控制一致。
5. **反馈下一轮。** 保存每个候选，包括变慢、相同、超时及验证失败。检查预期变化是否出现，例如尾块 Cube 工作是否减少、HBM 读是否下降、TSM 是否涨到降低驻留。资源工作量变化和 end time 一起解释。用同一时间轴画控制与候选的服务区间，记录采样的物理 CTA 和映射后的逻辑坐标。
6. **选优与复核。** 在通过相应语义检查的同契约候选中取完整 launch 最短值，并列保留起点。保存复跑回执。相对收益为 (起点−候选)/起点，加速比为起点/候选。只有经过实机重新执行的优化才能报告实机加速。时间预算不足按实际完成的边界汇报，保留复现命令。

| 观察到的现象 | PPU1.5 候选 | 必须复核 |
|---|---|---|
| 多个查询头重复读取只读 K/V，跨 CTA 流量偏高 | 试 CTA panel，调整相邻块的 head 与 query 对应关系 | 坐标双射、输出写者、原子冲突；比较 HBM、LLC、每 CE 的 L2 和返回流量 |
| Cube 等搬运，TSM 有容量余量 | 调整 BK 并用两个槽预取，分别建生产完成与槽位复用的依赖 | 相邻 K 的累加顺序、每槽地址范围、TSM 与寄存器驻留、最后一块的 drain |
| 有效 M 很小或专家尾块多，填充开销大 | 保留有效写回，只将计算高度取到硬件支持的对齐粒度 | 有效行、向上补齐后的 Cube FLOP、越界读、路由顺序和门控舍入 |
| 访存、SFU、SIMD 被长前驱串行挡住 | 提前无依赖 LSE 或输入读取；比较合法的 phase window | 核查 RAW/WAR/WAW、屏障、跨迭代边和临时缓冲别名。提前读出的值须保持有效 |
| 各资源几乎没有并发的 CTA | 先算 grid 维度和候选实际映射，再尝试 tile 内排程 | 单 CTA 与一维 grid 上的 panel 可能完全同序，记录相同结果 |
| 解包或重排占用明显 | 单独记录 gather、unpack、scale、GEMM、写回的端到端边界 | FP4/FP8 格式、scale 分组、舍入和 cache 假设；显式服务估计单列 |

### 本仓复现示例

在仓库根目录创建一个空输出目录。运行 python tuning_tile_1203/ppu15-1203/sweep.py bf16 OUT，检查 BN=256、BK=128 的单缓冲回执和 double.json，并比较两个版本的有用工作量、槽位容量与 CTA 0 服务图。对于 PPT 的独立工作负载，使用 python tuning_tile_1203/ppu15-1203/slide_sweep.py act_fp8 OUT。读取每种调度的独立计时，即使前后相等也保留两次结果。完整命令与各回执入口见 tuning_tile_1203/ppu15-1203/README.md。


## 工具入口与每轮复盘

开始前读取 [调优和审计工具索引](references/tuning-tools.md)，按算子契约选择入口。复用脚本时先核对其固定形状、布局、输入来源和上游引擎，迁移到新的 batch 必须替换实际绑定并重新核验。

每轮结束后，把有效候选、无收益候选、失败原因、正确性边界和可复现命令更新到本技能的 references/batch-20261203.md，并在后续轮次追加对应日期的回执索引。用完整网格的运行结果更新结论。每项保存输入与 DSL 哈希、有效 profile、所有候选及选择依据。

对于长时间运行，使用可恢复的后台进程并保存 stdout、stderr、进度和完成回执。仅在计时结果文件完整且通过审计后标为完成。非均匀 family 逐个保存分域 DSL，验证分区覆盖和唯一输出写者。允许对宿主编译或缓存数据结构加速，采用前以参考实现核对周期与流量。宿主耗时与 PPU 模拟耗时分别记录。
