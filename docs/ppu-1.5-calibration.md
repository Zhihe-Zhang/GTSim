# PPU 1.5 参数校验清单

**2026-11-28 实卡补测入口：** [内网校准操作手册](../../PPU-benchmark/docs/INTRANET_CALIBRATION.md) 提供运行命令、独立吞吐/依赖链、Cube/Vector 执行粒度、TSM 混合带宽、缓存依赖读取和参数分析方法；[ISSUE 7](issue/007-ppu15-compute-roofline-model.md) 记录对应模型要求。数据和分析结果均留内网。新探针尚待 PPU SDK 编译与上板验证，不能将脚本生成的候选值直接视为已校准参数。

适用范围为 PPU 1.5 的单卡 BF16 GEMM 和 TileLang 导入算子。设备峰值和容量使用 2026-11-24 用户提供的规格，周期级时序仍标记为 **UNCALIBRATED**。报告实机预测误差需要该 SKU 的微基准和独立验证形状。默认值见 [PPU 配置](../configs/ppu15/device.cfg)，手写 GEMM 的分块、复用和依赖见 [GEMM 构图器](../workloads/gemm/gemm_ppu15.cpp)。

**如何逐项更新**　每一行有固定编号。标为「源码」的部分可由列出的软件实现复核，「条件推断」需同时保留其前提，「假设」是可替换的模型输入，「待建模」表示目前由其他参数合并表示或省略。取得证据后在文末登记编号、设备 SKU、SDK/编译器版本、测量条件、原始报告位置、实测范围和采用值。一个字段的测量结果只更新对应字段。多个字段并列时按配置键分别登记。

## 1. 设备拓扑、调度与驻留

| 编号 | 配置键或结构 | 当前取值与依据 | 如何校验 |
| --- | --- | --- | --- |
| TOP-01 | `cu_count` | 39 个活跃 CU。按用户规格的 4,096 FP16 MAC/CU/周期和 1.3 GHz 反算，全卡 415 TFLOP/s 对应约 39 CU。项目架构图画出 10 CE × 4 CU | 保存目标卡设备属性、可见 CU 数及分区配置 |
| TOP-02 | `cus_per_local_cache` | 按图每 CE 4 CU 共享 L2。模型连续编号分组，39 CU 得到 9 组 4 CU 和 1 组 3 CU，实际屏蔽位置未知 | 对照 SKU 拓扑，在可定位 CU 时比较同 CE 与跨 CE 的缓存复用 |
| TOP-03 | CU 组件队列 | 就绪节点按 DAG 和各自的组件容量进入服务。SIMD、SFU 按 CU 总速率处理元素，组件之间可以重叠。旧 profile 的 `schedulers_per_cu` 和 `scheduling_policy` 仅作读取兼容 | 在同一 CU 对比独立向量节点、依赖链和 SIMD/SFU 混合负载，分别校验吞吐、延迟和重叠 |
| TOP-04 | `matrix_instances_per_cu`、`copy_command_instances_per_cu` | 规格给出 8 TFU/CU。模型用一个聚合矩阵实例和一个 AIU 命令入口。SIMD 与 SFU 各有一份 CU 容量 | 同一 CU 分别运行独立 MMA 和 AIU，再并行运行两类，比较吞吐 |
| TOP-05 | `startup_delay_cycles`、`block_schedule_latency_cycles` | 均取 0 周期。模型按 block 轮转放置，驻留资源足够时补入 | 比较空 kernel、单 block 和多轮短 block 的设备端周期 |
| OCC-01 | warp 宽度、`warp_slots_per_cu` | 32 线程/warp，按提供的 8 WE/CU × 8 warp/WE 得 64 个驻留 warp/CU | 记录 Theoretical Active Warps Per CU 和 Block Limit Warps |
| OCC-02 | `max_blocks_per_cu` | M890P 设备报告给出 64 block/CU。准入还受 warp、寄存器和 TSM 容量约束。[原始报告与内网对照](issue/005-ppu15-public-performance-parameters.md#mem-20261126) | 选低寄存器、低 TSM 的 32/64 线程 block，读取 **Block Limit CU** |
| OCC-03 | `register_bytes_per_cu`、分配粒度 | M890P 报告 131,072 个线程寄存器/CU，按 4 B/个折合 512 KiB/CU。按 block 的分配字节数扣减。WE 内的物理分配及 warp/block 取整仍需校准。[原始报告与内网对照](issue/005-ppu15-public-performance-parameters.md#mem-20261126) | 分开扫描每线程寄存器数和 block 大小，记录 Block Limit Registers 的阶跃 |
| OCC-04 | `shared_bytes_per_cu` | 用户规格为 256 KB，按 256 KiB/CU 建模，按 block 扣减 | 扫描动态共享内存字节数，记录单 block 可申请上限和 Block Limit Shared Mem |

使用 device TIR 估算驻留时，`register_estimate_word_bytes` 默认 4 B。`register_estimate_warp_granularity_bytes` 和 `register_estimate_block_granularity_bytes` 控制额外取整，默认 0 表示该粒度尚未建模。TIR 估值按逻辑活跃字节并假设窄值可打包。取整后的估值若超过 CU 容量，按整 CU 容量扣减驻留预算，此时每个 CU 最多驻留一个 block。匹配的后端报告按实际分配字节替换估值。溢出搬运量由后端 trace 提供。

历史截图中 16384 个 block、256 线程/block、40 个寄存器/线程、0 B 共享内存、52.51 waves。若截图使用了 39 个活跃 CU，按每 CU 8 个 block 计算得到 52.51 waves。8 个 block 共需 320 KiB 寄存器，在 512 KiB 配置下能容纳，且恰用满 64 个 warp 槽位。[Asight Launch Statistics 与 Occupancy](https://help.aliyun.com/zh/document_detail/3030030.html)

## 2. 矩阵指令、寄存器与 kernel 映射

| 编号 | 指令或参数 | 当前取值与依据 | 如何校验 |
| --- | --- | --- | --- |
| ISA-01 | TC02 BF16 MMA | 源码可核。选用 `m16n16k16.row.col.f32.bf16.bf16.f32`，一个 warp 计算 8192 FLOP。每 lane 的 A/B 各 4 个 32 位输入，C/D 各 8 个 FP32。C 与 D 是指令接口，物理分配可复用 | 核对目标 kernel 的反汇编与动态 MMA 数。不同形状的 TC02 指令需分别绑定 [ACTLIZE 架构 150 分支](https://github.com/t-head/actlize/blob/v1.0.0/include/cute/arch/mma_ppu0010.hpp#L113-L146) |
| ISA-02 | `cube.bfloat16.float32` 的 II 字段 | 1 周期/条/聚合 CU 实例。若 BF16 和 FP16 同峰值，则 8,192 FLOP/周期/CU 在 39 CU、1.3 GHz 下约为 415.3 TFLOP/s | 单 CU 运行足够多的独立 BF16 累加链，增加链数直到吞吐饱和 |
| ISA-03 | `cube.bfloat16.float32` 的 L 字段 | L=9，加依赖唤醒 1 周期得到递推间隔 10，按 ISSUE 8 用户展开摘要条件采用；分型/PASM 归档待确认。不是单独实测的 MMA→VALU 延迟 | 对同一 FP32 累加片段执行不同长度的依赖链，取周期斜率并扣除循环开销 |
| ISA-04 | `cube.bfloat16.float32` 的 READ 字段 | 发射后 1 周期释放输入寄存器片段，假设。影响下一次片段覆盖 | 固定 MMA 数，比较交替使用两套寄存器和复用一套时的发射间距 |
| ISA-05 | `cube.float8_e4m3.float32` 的 II、L、READ 字段 | TileLang 的 FP8 GEMM 使用 `m16n16k32.row.col.f32.e4m3.e4m3.f32`，每条 16,384 FLOP。默认 1、16、1 周期均为假设。DeepSeek V4.1 参考实现的混合 GEMM 先读打包 FP4 权重并转为 FP8，再执行同一 MMA。 | 分别测 FP8 独立链吞吐、串联依赖延迟和片段复用，核对最终编译所选指令 |
| KER-01 | tile、warp 分工、K 范围 | **本 kernel 的选择**。64×64×32、TSM 双缓冲、1 个生产 warp 和 4 个消费 warp，每个消费 warp 负责 16 行。M/N 为 64 的倍数，K 为 32 的倍数 | 记录待仿真的 kernel 符号、编译参数、grid/block、静态/动态共享内存和分支路径 |
| KER-02 | TSM → 寄存器复用与布局 | 每个 warp 每段 K=16 读 1 份 A 和 4 份 B。A 横跨 4 个输出片段复用，4 个 warp 各自读 B。按有效 swizzle 计，B 进入 MMA 所需的列布局，额外重排暂计 0 | 对照 TSM 加载、转置、shuffle、寄存器移动及实际地址，按 warp 对账。一个逻辑片段读可对应多条机器指令 |
| KER-03 | `gemm_register_bytes_per_block` | 默认 16384 B/block，等于 64×64 个 FP32 累加器，仅作为本构图的驻留下界。A/B 片段、地址、生产 warp 和分配取整会提高实际用量 | 由编译器寄存器报告和 Asight 交叉确定分配量；检查 spill 后再填写此键 |
| KER-04 | 槽位、同步与输出转换 | A/B 两个槽位各自等旧 TSM 读取完成才覆盖。MMA 等寄存器片段和同一输出片段的累加结果。每个 warp 收齐 4 个最终片段后执行逻辑 cast/store；显式 barrier、地址指令及 spill 待建模 | 在反汇编定位同步、转换、写出指令，按真实发布范围和指令顺序比对 DAG |
| VEC-01 | `cost.OP.INPUT.OUTPUT.PACK` | FP16/FP32/FP64 add/sub/mul/FMA 分别为 256/128/32 元素/CU/周期；add/sub/mul 与 FMA 等结果吞吐是假设，FMA 报告 2 FLOPs/元素但只计一次元素服务。尾延迟 4 周期。`vector_width_elements_per_cycle` 仅是公共资源记账基准，具体操作使用 cost 表 | 分开测 MAC、加法、比较和转换的依赖延迟与吞吐 |
| SFU-01 | `cost.exp.*`、`cost.exp2.*` | FP16、FP32 EXP 均为 16 元素/CU/周期；EXP2 等速是假设，尾延迟 4 周期。不将 EXP 次数乘 2。FP64 EXP 拒绝；`sigmoid` 仍按显式取负、EXP、加法和除法分解 | 反汇编核对 `expf`、`exp2f` 和 `sigmoid` 的指令序列，再分别测吞吐和结果延迟 |
| VEC-02 | `cost.div.*` | 浮点除法使用 SIMD 的 4 元素/周期和 4 周期尾延迟，为具名回退假设。旧 `fp32_div_*` 键只在配置读取处转为 cost 表项 | 按编译选项确认指令路径，测依赖链和独立吞吐 |
| VEC-03 | 量化、整数与选值 | 打包、比较、整数算术及低精度转换沿用普通 SIMD 的有效速率。纯等宽位重解释沿用来源数据依赖。 | 反汇编确认向量打包宽度、整数除模优化和特殊转换的吞吐 |
| RED-01 | `cost.shuffle_xor.float32.*.0`、`cta_barrier_result_latency_cycles` | SHFL 每组 32 lane、32 元素/周期，尾延迟 4 周期，相当于 II=1、L=5；按 exchange 单位报告，独立于 SIMD。CTA 到齐后释放 1 周期。AllReduce 全链仍仅接受 FP32；FP16 输入需要 IR 中已有显式 FP32 转换 | 分别测单 warp shuffle 链、独立 shuffle 吞吐和多 warp 屏障，核对到齐等待与释放开销 |
| VEC-04 | cost 表中的 logical/lowered grain | FP16 基础算术逻辑行粒度 256，来自 ISSUE 7 用户假设；post-layout TIR 的 warp 命令暂设 32，不能从吞吐率或逻辑行粒度推导。其他粒度在表中逐项标注，未知项使用具名回退。保留有效 lane mask、每 lane 元素数和执行组；padding 不扩大寄存器或搬运 | 用编译产物核对实际命令范围，必要时提供前布局的行/轴元数据 |
| ISA-06 | `cube.INPUT.ACC` | 原生逻辑 tile 的 FP32/FP16/FP8/FP4 分型为 (m,n,k)=(16,16,8/16/32/64)，均设 II=1、L=16、读取释放=1。分型来自用户，延迟未测。BF16 等 FP16 为单独假设。现有 TileLang BF16/FP8 lowering 保留原指令描述 | 验证原生 FP4 MMA 是否存在、其输入打包和累加格式；不能据此宣称 TileLang FP4 直接 MMA 已接通 |

配置中的 `cube.INPUT.ACC=M N K II L READ SOURCE` 是逻辑 tile、新 MMA 名称和 TileLang TC02 指令别名共同使用的参数来源。BF16 和 FP8 分别按**单条 16×16×16 和 16×16×32 指令**计量。旧 `tc02_mma_*` / `tc02_fp8_*` 只在加载旧 profile 时转换，不能与对应 Cube 条目重复定义；旧 FP8 缺省字段仅继承旧 BF16 配置。目标算子二进制所选指令和实机时序按 ISA-01 至 ISA-05 校验。

`conversion.*`、`fp32_div_*`、`shuffle_*` 旧专用键同样只在加载时转换到 cost 表。规范化后相同精确条目的重复显式定义会报出两个冲突键，即使数值相同也不覆盖；不同精度、输出类型、pack 和通配回退仍可共存。完全没有 `cost.*` 的旧 profile 会将组件缺省值转换为带 `legacy_component_fallback` 来源的条目。请更新规范表中的单一条目，不要通过追加旧键覆盖新键。

## 3. AIU、TSM 与 load/store 指令

**ISSUE 8 依赖校准覆盖范围（2026-11-30）**：上表 VEC-01 的默认 tail=4 对 FP32 FMA 现有例外：`cost.fma.float32.*.0` 使用 tail=2，32 元素 warp 的最终间隔为 `ceil(32/128+2)+1=4`。BF16 Cube L=9，其他 dtype 的 L=16 不变；ISA-06 的统一初值须按此例外理解。RED-01 的 SHFL 数值不变，最终间隔 6 周期已有 1300 MHz BFly 链/PASM 支持。FMA/MMA 仅按用户摘要条件采用，不能继承 SHFL 的完整硬件核查状态。受控 TSM/KVD 热读链实得 37/15 周期，尚未对齐 31/91 的实机路径摘要；TSM=30、KVD=8 和 barrier=1 保留，barrier≈16 仍为待核查候选。详细口径与未确认项见 [ISSUE 8](issue/008-ppu15-dependency-latency-calibration.md)。

**LLC/Fabric 共享资源（ISSUE 7 §13）**：默认 `fabric_arbitration=ce_equal`，读返回和写数据共享 `device_cache_bytes_per_cycle=2048` B/核心周期；全片写方向另受 `device_cache_write_bytes_per_cycle` 限制。每 CE 读方向使用已有 `local_cache_fabric_read_bytes_per_cycle=256` 上限，写方向额外上限 `fabric_ce_write_bytes_per_cycle=0` 表示不添加未确认的限制。`fabric_direction_policy=equal_ready` 在同一 CE 内等权分配就绪方向，方向内按最早就绪请求服务；后台 LLC 回写按每个脏字节的最后写入 CE 归属竞争。所有策略均为待校准假设。

仲裁只推进剩余有效字节，等待 HBM 或目的缓存背压的数据不占份额。旧 LLC 入队字节收费与 CE 返回预约由这份预算替代；L2/KVD 自身带宽、缓存固定延迟、HBM 和 AIU/TSM 仍独立生效。`fabric_latency_cycles=0` 表示带宽服务结束后不再额外增加传播延迟，不把既有缓存延迟再算一次。可用 `--fabric-trace FILE.tsv` 导出每周期 CE 的需求、授予字节和阻塞标记；JSON 报告包含 `fabric`、`fabric_endpoints` 和 `fabric_drain_cycle`。内网校准时分别测饱和 CE 数、混合读写、背景回写和目的端阻塞，不能从单 CE 吞吐推断全片公平策略。

| 编号 | 参数 | 当前取值与依据 | 如何校验 |
| --- | --- | --- | --- |
| AIU-01 | global → TSM、描述符、命令拆分 | PPU0015 有 16 位元素的 AIU 加载和 swizzle 形式。构图将 A、B 各 4096 B 当作一条逻辑搬运命令。硬件命令数、合法尺寸及对齐依具体接口 | 对照目标 kernel 的 AIU 汇编、描述符、张量布局与步长，统计每 tile 命令数 [PPU0015 AIU 实现](https://github.com/t-head/actlize/blob/v1.0.0/include/cute/arch/copy_ppu0015_aiu.hpp) · [Triton AIU 接口](https://github.com/t-head/triton-for-sail) |
| AIU-02 | `copy_setup_cycles`、`copy_command_interval_cycles` | 启动 16 周期，独立命令间隔 1 周期，假设 | 测小 tile 单次延迟和多条独立命令的发射斜率 |
| AIU-03 | `copy_bytes_per_cycle` | 64 B/周期的请求发出速率，假设；缓存、队列和 TSM 写入仍可限速 | 在缓存热状态下扫 tile 大小和同时在途命令数 |
| AIU-04 | `copy_destination` | `shared_write_port`。模型收到完整源 tile 后占用 CU 的 TSM 写端口，写完后消费者可见。分段直通、专用端口和完成通知语义待核 | 比较纯 AIU、AIU 与普通 TSM store 并发，以及依赖消费者首次可读的周期 |
| TSM-01 | `shared_port_mode`、`shared_latency_cycles`、`shared_bytes_per_cycle`、`shared_queue_depth` | PPU 默认 shared：CU 读写共享 128 B/周期，固定开销 30 周期，两方向各 64 队列项。30 周期从 TSM 入队起算，是 GPU 参考的端口级假设，并非 PPU 测量；读写对称也未测。前级 LD/ST tail 单独存在，不能把总时间再解释为 GPU 的约 29 周期测量。H100 保留 independent | 分别测串行读延迟、并发读/写吞吐和增加在途请求后的饱和点 |
| TSM-02 | `tsm_read_bytes_per_lane`、bank/swizzle | TileLang V3 按 64/128 B 布局求物理地址，默认每个目标 lane 每次取 4 B，512 B 分 4 笔。假设 32 个 4 B 单端口 bank，同 word 合并。每笔的数据服务周期取两个下限的较大值，即请求字节数除以读带宽向上取整，以及最忙 bank 的不同 word 数。手写 GEMM 和历史 DAG 仍沿用 swizzle 零罚时近似 | 用连续、同 bank 不同 word、同 word 子字访问和转置微基准，分别核对硬件分拍、bank 数与端口、广播和罚时 |
| LSU-01 | `load_store_batch_bytes`、`load_store_width_bytes`、`load_store_tail_cycles` | LD/ST 流水线默认每批 128 B、128 B/周期、尾延迟 4 周期。具体事务还受访问路径和合并规则约束 | 测不同宽度及对齐的 TSM 读、全局 store，区分指令发射和端口完成 |

## 4. CE L2、全片 LLC、显存与时钟

在途限制采用 `cache_inflight_requests`、`local_cache_inflight_requests`、`kvd_inflight_requests`，分别作用于全卡 LLC、每 CE L2、每 KVD 实例。当前默认是 ISSUE 11 的临时放宽场景：三个 inflight 和三个 queue depth 均为 1,000,000，标记 `memory_concurrency_policy=relaxed`，不是实测 outstanding 容量。原生细粒度模式包含入口排队、等待回填/写回执及完成延迟，收到本级完成事件后释放；区域模式仅在实际访问的层级预约。有限容量对照须同时设置 inflight 与 queue depth，报告生效最小值。详见 [ISSUE 11 §14](issue/011-tile-region-roofline-model.md#14-复审修复记录2026-12-01)。

对应的 `cache_writeback_bytes`、`local_cache_writeback_bytes`、`kvd_writeback_bytes` 默认各 262,144 B，表示各实例尚未得到下层完成回执的脏数据总量。LLC 的回执来自 HBM。这些容量均为未校准假设，可用 65,536、262,144、1,048,576 B 扫描敏感性。超过预算的单次脏数据按有效范围分段交付，源缓存保留该项直到分段完成。排队与在途回写共用此预算。

`block_placement=dynamic` 默认从待分派 block 按 ID 顺序尝试，轮转搜索具备足够资源的 CU。显式 CU 亲和性优先，已启动 block 固定在其实际 CU。`fixed` 使用原有预分配模式。`block_schedule_latency_cycles` 继续决定资源释放后的再分派延迟，动态搜索会跳过暂时放不下的 block。此策略为通用模型假设。

`shared_requests_per_cycle` 作用于每 CU 的 TSM 读、写端口，各端口独立计费。0 为纯字节带宽模式，正整数为每周期请求速率。默认 1 保留逐笔至少一周期的兼容假设，尚未校准。设置 0、1、2、8 可比较相同总字节数的不同拆分。AIU 目的端使用共享写端口时共用普通 store 的预算，配置独立写端口时使用该端口自身预算。前端 LD/ST 批宽、速率和尾延迟仍由 `load_store_*` 参数指定。

表内带宽均为字节，缓存时序按模拟器核心周期。当前逐级统计 request/hit/downstream，跨级计数不能直接相加当作显存流量。

| 编号 | 层级与配置键 | 当前取值与依据 | 如何校验 |
| --- | --- | --- | --- |
| KVD-01 | `cus_per_kvd`、`kvd_bytes` | 默认每 CU 一份 64 KiB 的 KVD，容量和分组均为实验假设。实例跨 block 保留缓存状态，共享组限于同一 CE。设 `cus_per_kvd=0` 可对照关闭。 | 固定只读地址，确认 warp 放置后，对比同 CU 跨 WE 与同 CE 跨 CU 的复读；用 ACU 的 KVD 命中与下行 L2 字节区分两级复用。[ISSUE 6](issue/006-ppu15-roofline-transfer-bytes.md#kvd-lru) |
| KVD-02 | `kvd_bytes_per_cycle`、`kvd_write_bytes_per_cycle`、`kvd_latency_cycles`、`kvd_queue_depth` | 每实例总预算和写上限均为 128 B/核心周期，访问延迟 8 周期；队列暂放宽为 1,000,000 项，仍待校准。普通全局读分配，store 写穿且仅刷新热行。AIU 从 CE L2 进入。 | 分别测 KVD 热读、冷热 store 和 AIU 的请求计数。跨 CU 一致性、KVD 与 TSM 的容量联动待测。 |
| L2-01 | `local_cache_bytes`、`local_cache_latency_cycles` | 将估计的容量解释为每 CE 1.5 MiB，命中 30 周期为假设 | 单 CE 扫依赖访问工作集，再跨 CE 测相同地址 |
| L2-02 | `local_cache_bytes_per_cycle`、`local_cache_write_bytes_per_cycle`、`local_cache_queue_depth` | 由 BM 的 L2 面向 L1 的向量流量反推，每 CE 单向读约 1024 B/周期、单向写约 256 B/周期。模型使用 1024 B/周期总预算，写上限 256 B/周期。队列暂放宽为 1,000,000 项；容量和混合仲裁仍为假设。 | 同 CE 多 CU 扫读写比例，对比实测和模型的并发读写吞吐。[计数器与数据来源](issue/005-ppu15-public-performance-parameters.md#bw-20261126) |
| L2-04 | `local_cache_fabric_read_bytes_per_cycle` | 每 CE 用独立的 256 B/核心周期预算接收 LLC 返回的填充数据。同一 CE 的在途重叠范围只扣一次返回带宽。旧配置省略此键时沿用无独立限制的模式。 | 固定下行字节数，对照同 CE 与跨 CE 的访问。fabric 写预算和混合仲裁待测。[接口速率](issue/005-ppu15-public-performance-parameters.md#bw-20261126) |
| L2-03 | `local_cache_write_miss` | `write_through`。CE L2 按有效字节把 store 交到 LLC，冷写无需分配本地缓存行。store 等待下层接收及两级缓存延迟。 | 对比冷写、热写、先读后写与 CE → LLC 的写计数 |
| LLC-01 | `device_cache_bytes`、`device_cache_latency_cycles` | 全片 32 MiB、命中 100 周期，假设。架构图两侧 LLC 合为一个共享资源，Fabric、分片哈希及逐跳延迟待建模 | 选超过 CE L2 的工作集，改变地址分布及跨 CE 的访问组合 |
| LLC-02 | `device_cache_bytes_per_cycle`、`device_cache_write_bytes_per_cycle`、`cache_queue_depth` | 全卡 LLC fabric 的单向读和单向写在 1.3 GHz 时各约 2.66 TB/s。模型配置总预算和写上限均为 2048 B/周期。混合流量共用该预算；队列暂放宽为 1,000,000 项，其容量仍待实测。 | 扫并发读写比例，核对 LLC fabric 流量、利用率及等待。[计数器与数据来源](issue/005-ppu15-public-performance-parameters.md#bw-20261126) |
| LLC-03 | `device_cache_write_miss` | `allocate_written_bytes`。LLC 分别记录有效范围与已写范围，读取未覆盖的数据时只填充缺失范围。驱逐时仅写回脏字节。 | 扫连续覆盖、稀疏写、写后读与容量驱逐，分别对账 kernel 窗口写入和 HBM 回写 |
| MEM-01 | `cache_line_bytes` | KVD、CE L2 和 LLC 共用 128 B 的索引和容量分组。各级端口按经过的有效字节计服务时间，部分未命中仅向下层请求缺失范围。物理事务粒度待核。 | 扫偏移、步长、小块尺寸和发起 warp 数，对比逻辑字节与各层请求字节 |
| MEM-02 | `dram_size_bytes` 或 `dram_size_gib`、`dram_bandwidth_gbps` | M890P 运行时容量 154,618,822,656 B（144 GiB），模型读写共享 3,200 GB/s 整卡预算。 | 分别测超 LLC 连续读、写和混合的持续带宽。[原始报告与内网对照](issue/005-ppu15-public-performance-parameters.md#mem-20261126) |
| MEM-03 | `dram_latency_cycles` | 下层 miss 额外延迟 300 周期，假设；与各级缓存命中时间分开 | 用超 LLC 的冷依赖链测端到端时间，以冷热差值约束 miss 开销 |
| CLK-01 | `core_frequency_mhz`、`memory_frequency_mhz` | 按设备名义频率取 1,300 MHz 核心和 1,600 MHz 显存服务 tick。每 tick 2,000 B，折合约 2,462 B/核心周期。DRAM 延迟仍按核心周期计量。 | 同次运行记录核心/显存工作频率、负载和功耗状态，再换算微秒 |

## 5. 首轮校验与记录

1. **先校形状和字节。** 执行 `./build/gtsim_gemm --arch=ppu15 64 64 32`。该手写 kernel 应有 32 条 TC02 MMA、262144 FLOP。AIU 搬 8 KiB、TSM 读 20 KiB（A 为 4 KiB，B 被 4 个 warp 分别读取共 16 KiB），最终输出 8 KiB。缓存命中和总周期由配置决定。
2. **再校依赖与驻留。** 执行 `./build/gtsim_gemm --arch=ppu15 128 64 96`。两个 block 各经历三轮 K，覆盖槽位首次复用。对账 192 条 MMA、1572864 FLOP、AIU/TSM 读/输出分别为 49152/122880/16384 B。用同一实机 kernel 的反汇编和 Asight 启动报告校 ISA-01、KER-01 至 KER-04、OCC-01 至 OCC-04。
3. **最后校周期。** 先拟合 ISA-02、ISA-03 及各条搬运路径，再用未参与拟合的形状检查整算子。分别记录最后一个逻辑 store 开始、缓存接收最后一笔输出事务、全部节点完成的周期。与实机对照时标明使用哪一个观察点。固定设备频率、冷热状态、重复次数和离散范围。

| 编号 / 配置键 | SKU、SDK、kernel 版本 | 实验证据与条件 | 观测值及范围 | 采用值 / 状态 |
| --- | --- | --- | --- | --- |
| （待首份实机报告填写） | | | | |

### 规格更新后的仿真对照

使用相同的 TileLang device TIR 重放。下表记录 `4dce1d5` 的历史模拟器周期，用于验证当时参数更新的影响。CU 组件模型的结果见 [ISSUE 3](issue/003-tilelang-fragment-layout-and-dependencies.md)。

| 算子 | DAG 节点 | 旧 profile | 峰值 profile |
| --- | ---: | ---: | ---: |
| BF16 GEMM，AIU 开启 | 810 | 4,425 | 4,308 |
| BF16 GEMM，AIU 关闭 | 954 | 8,080 | 7,904 |
| FP32 Softmax，32 线程 | 30 | 1,046 | 1,040 |
| FP32 Softmax，128 线程 | 177 | 1,260 | 1,236 |
