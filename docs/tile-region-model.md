# 区域级模型（ISSUE 11）

**2026-12-02 更新：默认入口已切换到 ISSUE 13 的四类基础参数模型。**
参见 [tile 基础参数模型](tile-basic-model.md)。以下为 `--model legacy` 的历史成本说明；
其中请求额度、计算 tail、CopyCommand 与额外驻留限制不再适用于默认 basic 路径。

2026-12-01，分支 `feature/tile-region-model`。成本算法 `region-fluid-first-chunk-v1`，
输入支持 `gtsim.region.v1/v2` 和 `gtsim.region.family.v1`，报告 schema `gtsim.region.report.v2`。

新增自动结构化 TIR 提取、有效字节缓存后端和有界事件运行。它使用独立入口，
没有修改现有 TileLang adaptor、V1–V8 DAG 的执行逻辑。复审后默认 profile 统一放宽了
未经校准的请求并发限制，因此使用新默认配置的细粒度结果也可能变化；历史配置仍可显式选择。
不需要 PPU SDK，也不展开 warp、MMA 分型或 SHFL 指令实例。

缓存/NoC 是使用同一 profile 的 Python 事件后端，没有直接复用原生 C++ 每周期状态机。
不声称与旧模型逐周期等价，实卡精度尚未校准。非均匀控制域由实际整数输入和区间分区
生成 tile 模板；缺少必要输入或无法证明的语义仍明确报错。

`b7a2fff` 的覆盖验收：官方归档中已有细粒度成功记录的 **19/19 个内核**通过完整 grid 的直接 tile
构建/依赖校验；另有 **9 个扩展用例**完整运行 tile 仿真，并对照 fine adaptor 的逻辑搬运量、
TSM 字节与 MMA 数量。详见 [本轮覆盖记录](benchmarks/issue11-tile-coverage-results.json)
及 [ISSUE 11 §16](issue/011-tile-region-roofline-model.md#16-覆盖扩展与本轮修复2026-12-01)。
前者不是 19 个内核的完整仿真；复杂异步控制域构建仍可能耗费数分钟，需要继续优化。
后续聚合语义修复与 **56/56** 回归结果见 [ISSUE 11 §18](issue/011-tile-region-roofline-model.md#18-聚合语义修复与等价表达验证2026-12-01)；
该轮没有重新执行上述 19 个大内核审计。

最新状态与副作用修复见 [ISSUE 11 §20](issue/011-tile-region-roofline-model.md#20-已知状态与跨迭代副作用修复2026-12-01)：
整数循环在隔离状态中逐轮采样；分支或地址随状态改变时保留明确边界。
普通 store 和 intrinsic 共用跨迭代 RAW/WAR/WAW 证明，独立访问仍可聚合。
这会修正错误聚合的工作量与预测周期；新增 10 项回归不代表重新完成官方大内核全 grid 验收。

参数化循环后续修复见 [ISSUE 11 §22](issue/011-tile-region-roofline-model.md#22-参数化循环的状态与初始化修复2026-12-02)：
重复 phase 必须证明已知整数状态在完整 period 后不变，否则使用有界顺序提取；余数继续推进状态。
初始化按迭代的实际生产/消费顺序独立检查，全域地址并集仅用于别名分析。
合法前缀递推可保留参数化表示；任意整数递推的符号求解仍未实现。

此前复审修复和完整运行记录见 [ISSUE 11 §14](issue/011-tile-region-roofline-model.md#14-复审修复记录2026-12-01)
与 [机器可读验证](benchmarks/issue11-review-results.json)：完整 4096³ split-K 预测约 1090.994 μs，
宿主仿真约 593.994 s、RSS 97,497,088 B。预测变化来自模型边界和默认并发场景修复，尚未完成实卡精度校验。

## 运行

```sh
python3 scripts/gtsim_region.py workloads/regions/elementwise.json \
  --arch ppu15 --report build/region-elementwise.json

python3 scripts/gtsim_region.py workloads/regions/softmax.json \
  --report build/region-softmax.json --trace build/region-softmax.jsonl

python3 scripts/gtsim_region.py workloads/regions/gemm4096.json \
  --report build/region-gemm4096.json --trace build/region-gemm4096.jsonl --trace-cta 0

# 自动提取，不构造旧 warp DAG
python3 scripts/gtsim_region.py tests/data/tilelang/aiu_on.json.gz \
  --report build/aiu-on.json --emit-region build/aiu-on.region.json \
  --trace build/aiu-on.jsonl --trace-cta 0

# 原始完整 4096³ split-K，全部 4096 CTA 参与，trace 只筛选输出
python3 scripts/gtsim_region.py \
  tests/cases/alibaba_tilelang/gemm_splitk_4096/ir/gemm_splitk.json.gz \
  --report build/splitk.json --emit-region build/splitk.region.json \
  --trace build/splitk.jsonl --trace-cta 0 --progress build/splitk.progress.json
```

`--validate-only` 只验证协议、依赖和容量并输出工作量；`--profile` 指定同格式的 PPU 配置。
默认寻找仓库或安装目录的 `configs/ppu15/device.cfg`，也支持 `GTSIM_CONFIG_DIR`。
不支持的架构、字段、控制流和模式报错；不会静默换成旧模型或混加两种预测时间。
安装后的入口为 `gtsim_region.py`。输入、配置、输出不得使用同一路径。

`--inputs` / `--kernel` 支持整数绑定和 PrimFunc 选择。默认 `--fallback error`；
`--fallback report` 仅输出未支持原因，不生成预测周期；`--fallback fine --sim build/gtsim_ir`
明确调用现有细粒度入口完成整例，使用相同 profile，输出 `.fine.json/.fine.tsv`。
不将两种模型的耗时相加。`--emit-region` 工件可直接作为输入复用，没有自动 DAG 缓存命中机制。

## 协议与执行边界

可运行 JSON 见 [逐元素链](../workloads/regions/elementwise.json)、
[多行 softmax](../workloads/regions/softmax.json)、[GEMM](../workloads/regions/gemm4096.json)。
这三个文件是验证协议的手写输入，运行器内没有按算子名称分支的逻辑。

| 字段 | 含义 |
|---|---|
| `grid`, `lanes` | CTA 数量和 CTA 内独立逻辑行/view 数；lanes 不是硬件 warp 数 |
| `cta` | warps、寄存器字节、TSM 字节及来源；用于 CU 驻留预算 |
| `allocations` | 相互不别名的命名分配，storage、每行每槽 bytes、slots、lane_stride、cta_stride |
| `views` | 分配内的连续范围：offset、shape、dtype；同分配的重叠 view 被识别为别名 |
| `templates` | 区域操作图、每块工作量、块数、首尾/递推约束、view 和流水依据 |
| `phases` | 明确有 CTA 全体完成边界的顺序阶段；必须解释 `boundary_reason` |
| phase `iterations`, `window`, `window_kind` | 参数化迭代数；窗口分类为 semantic、software 或 conservative；不建立整个循环 DAG |
| region `reads`, `writes` | 实际跨区域存储访问；寄存器、TSM 和 global 均可引用 |
| region `depends` | predecessor、iteration distance、same/all lanes、view、complete 事件、reason |

分配在 CTA 生命周期内保留；`slots` 是显式循环槽位，迭代 i 使用 `i % slots`。
一个槽位的大小为 `bytes + (lanes-1)*lane_stride`。全局地址的逻辑偏移为
`cta*cta_stride + slot*slot_size + lane*lane_stride + view.offset`；
寄存器和 TSM 地址属于本 CTA。v1 仅验证这些范围及依赖，不用它们做缓存查询。
不同 phase 的迭代索引从 0 重启；跨 phase 要保留指定槽内容时，应显式分配独立 view，
不能假设自动选择上一 phase 的“最后一个槽”。

同迭代 RAW/WAR/WAW 必须有可达顺序。多迭代窗口下，覆写同一物理槽前必须有
距今 `slots` 次迭代的释放边；验证器检查包括最后读者在内的冲突访问。
distance 为正的边必须写 `initial: "ready"`，声明负索引前驱是程序的初始化条件。
仅 semantic/conservative 的 `window=1` 是整次迭代完成边界；software 的批次为 1 也不限制并发。
省略 `window_kind` 保持旧 semantic 含义。全局可能相互重叠的跨 CTA 写入被拒绝，
不能将 split-K atomic 简化成互不竞争的普通写。

v1 的保守边界包括：不支持非连续 view、掩码地址集合、条件循环或动态地址别名；
跨行写必须能由 allocation 的步距证明互不重叠。尾行或尾块使用独立模板表达，
不能把不等长的块塞进等长 `chunks`。区域只发布最终 `complete`，
若消费者需要中间结果，应拆开区域，不能给整区域输出设置提前就绪。

v2 新增稀疏 `ranges` 和五维 `shift=[blockX,blockY,blockZ,iteration,lane]` 字节位移。
实际 memory 操作必须由同区域的 read/write view 声明；全域检查越界和别名，不能只验证第 0 次迭代。
普通跨 CTA 写必须证明不重叠；atomic 保留在 LLC 的读改写和写入确认。
多行的全局输出使用实际 `shift[4]` 证明行间读写不冲突；不因全局 allocation 没有私有
`lane_stride` 就拒绝正常写回，也不允许地址重叠的行被错误当成独立任务。

## 成本与流水近似

纯计算的 `execution: stream` 在区域模板中保留首块小图和一次剩余工作量服务。
下面的首块/稳态公式适用于这种流体摘要。含缓存访问的 `chunk_stream` 使用另一种执行方式，
保留有界 chunk 小图及每个 chunk 的真实缓存完成事件，见本节末尾。

1. **首块**：按操作图依赖推进。每个操作先竞争物理资源，服务完成后经过结果 tail；
   消费者等待所需前驱。独立分支可同时推进。
2. **稳态**：首块所有输出就绪后，将其余 `q-1` 块按物理资源汇总为一个流体工作量向量。
   同一 FU 的服务相加，不同 FU 同时受各自共享预算约束。
3. **收尾**：稳态服务全部完成后经过显式 `drain_cycles`，最后发布区域完成。
   没有独占资源等待固定 latency，也没有再次收取首块服务。

无外部竞争、线性 add→exp 链时为
`L_add + L_exp + (q-1)*max(I_add,I_exp)`。
add→exp→mul 时稳态 VALU 是 add 和 mul 的服务之和。
这是将填充、稳态和收尾分开的近似，不是所有微流水的精确解：
首块期间其他块的服务没有独立表示，复杂回入/多输出流水需拆区或另行扩展模型。
`execution: stream` 与 `evidence` 是输入作者提供的实际流水假设，运行器没有证明编译器采用了该安排。
非流水小图使用 `execution: dag, chunks: 1`；顺序重复应使用迭代与反馈边。

`execution: chunk_stream` 中的操作列表包含全部有界 chunk，工作量只计一次。
每块访问实际的 KVD/L2/LLC/HBM，经过容量、命中、替换、地址锁、背压和共享带宽仲裁；
消费者只在该块前驱完成后就绪。因此部分命中可以与其他块的 miss 重叠，不能对整个搬运区域
无条件套用 `max(计算, 搬运)`。模板内输出通过 `operation_ready/operation_complete` 可追踪，
跨区域仍保留最终 `complete` 边界。尚未证明分区的访问继续使用保守聚合。

循环聚合前检查各迭代真实读写范围的 RAW/WAR/WAW；目的地址互不重复本身不能证明独立。
跨元素递推保留有序语句及依赖，固定目的地址的均匀单链才可使用 recurrence 摘要。
barrier、commit、wait 及含 workspace 同步的规约保留执行次数和控制状态。

memory 的 `repeat` 只计重数，不为独立读添加完成依赖。重复读按实际缓存额度并发访问，
每次入队后重新查询缓存；未入队重数使用一个 FIFO 游标，活动状态由硬件额度约束。
重复写与 atomic 的重叠地址顺序仍保留；父操作等待全部访问完成，不复用首轮命中结果或提前发布结果。

`recurrence: first_result` 从配置推导首块结果路径的无竞争延迟，作为后续块的最小间隔。
因此增加递推块数不会凭空达到 FU 峰值。`recurrence_cycles` 可表达另有依据的间隔，
但必须给 `recurrence_source`；不得与自动推导同时使用。
额外 `drain_cycles` 必须给 `drain_source`。归约不是按元素数直接除算力：
示例显式记录局部合并、交换、依赖深度和最终值边界，不求实际浮点数值。

### 同一硬件参数来源

- `vector` 读取 `cost.OP.INPUT.OUTPUT.0`，按与原生端相同的精确项/通配项优先级查表；
  服务为补齐元素数/rate；显式输入默认 **logical grain**，device TIR 提取使用 **lowered grain**。`elements` 是每块的有效元素数，
  每块独立向 grain 补齐；不能用任意切块改变真实执行粒度。不同 dtype 仍映射到同一 SIMD/SFU/SHFL。
  可选 `rounding_groups` 显式保留不同物理执行组的取整边界，必须是正整数列表且总和等于
  `elements`。服务量为 `sum(ceil(n / grain) * grain for n in rounding_groups) / rate`；
  未提供时等价于 `[elements]`。把 `[4]`、`[12]` 两个独立执行操作合并为一个语法节点时，
  应保留 `[4, 12]`，不能擅自改为 `[16]`。独立读写范围不足以证明能共用一次执行。
  语义归约由 device IR 的调用位置、内部迭代、静态掩码和 Fragment 布局补充执行分组：
  同一 shuffle 指令覆盖的多个逻辑输出只计一次参与线程工作量，各 warp 单独取整；
  重复承载有效值的线程仍计入参与量。逻辑归约算术与输出范围保持独立，跨 warp 的 TSM
  交换、屏障边界和 workspace 复用依赖保留。无法证明映射时明确报错，不按输出数猜测。
- `cube` 读取 `cube.INPUT.OUTPUT` 的 m/n/k、II、L。服务为
  `ceil(M/m)*ceil(N/n)*ceil(K/k)*II`，报告有效/补齐 FLOPs 和分型数。
  MN 独立累加器不足时，还用 `(depth-1)*max(MN_frag*II,L)+MN_frag*II`
  限制服务进度；末结果加 `max(0,L-II)`。它是同参数来源的递推近似，不产生逐分型节点。
- `port` 记录明确指定端口的有效字节数及配置 latency。
  不因为跨区域就添加寄存器写回/重读。中间值的存活和 CTA 资源预算由输入声明，
  分配总量必须不超过该预算；当前不从操作图推断寄存器存活峰值。

每份报告保存配置、输入和实现模块 SHA256，列出实际使用的成本项及其 source。

## 并发与内存模型限制

运行器按事件推进，在服务完成、latency 到期和驻留变化时重新分配份额。
有共同资源的作业按**相对于各自独占速度的 max-min 公平分配**推进，所有资源约束同时成立。
这是计算和普通端口的明确仲裁规则；v2 LLC NoC 单独采用 CE/方向均分。
每个 CU 的 SIMD/SFU/SHFL/Cube、TSM/KVD、每 CE 的 L2/RETURN、设备级 HBM/LLC 分别归属真实共享实例。
L2 写同时消耗聚合 L2 与写方向上限；读写 HBM/LLC/TSM 共享预算。

`memory_model: explicit-service` **没有缓存命中、替换、请求数上限或 outstanding 背压**。
路径和经过每层的字节由输入明确给出；不会自动根据 tile 推算 miss，也不把一个 tile 算成一个硬件请求。
因此，内存成本可用于验证带宽竞争和守恒，不能用它宣称已完成 TILE-04。
HBM 的配置 latency 和端口周期直接用于连续事件时间，尚未复现原生内存时钟离散 tick。
自动提取使用 `effective-byte-hierarchy`，其口径见下文。

CTA 采用按 CU 轮转、满足 warps/register/TSM/block 上限才驻留的策略；超容量直接报错。
v1 要求 profile 中 kernel/CTA 调度固定延迟为零，不静默丢弃非零配置。
v2 的 `compute_cycles` 结束于最后 CTA；`cycles` 还包含脏 LLC 的最终 HBM drain。

semantic/conservative 的区域状态上界约为：驻留 CTA 数 × lanes × window × phase 内区域数。
software 使用参数化前驱完成域，只实例化依赖已就绪区域；在同一时刻排完全部就绪批次，
不推迟其服务。已完成区域立即回收，未就绪实例不建立状态，无全 grid scoreboard。
实际并发区域、请求及计时器仍占内存；不能把软件窗口作为它们的硬件额度。
报告中的 `peak_active`、`events`、逻辑区域总数分别统计，不把逻辑总数冒充内存中的实例数。

## 验证与当前证据

`tests/region_model.py` 覆盖解析失败、公式、同资源累加、多 dtype/短行补齐、分支汇合、
producer→reduce→最终值消费、反馈、逐行/全行就绪、Cube 分型与 MN 不足、
双缓冲释放、单/多 CU 竞争、带宽瓶颈、占用、内存有界和 trace 筛选不改变结果。
另对随机需求向量检查所有资源预算和 max-min 饱和条件。
运行结束独立核对模板累计的物理服务量与调度器实际消耗量，不能丢失或重复服务。

三个示例的实现边界：

- elementwise：4096 元素、32 块的 add→exp→mul，无虚构内存流量；当前配置预期 270 cycles。
- softmax：八行、每行 1024 元素，寄存器输入/输出；采用保守的六阶段划分，
  共 48 个区域，局部归约和蝶形最终归约都保留反馈。没有宣称已经自动融合成文档示意的 24 个区域。
- GEMM：完整 4096³，普通 GEMM，1024 CTA，每 CTA 128 次 K 迭代，两个 TSM 槽；
  输入是预先打包并为每 CTA 复制的 A/B tile 流，不包含打包成本。只最终写一次 FP32 C。
  **不是**归档的 split-K=4、atomic 写回、带真实地址缓存路径的 TileLang 内核。
  两者不能据此计算预测误差或等语义加速比。

区域 JSONL trace 记录 view/CTA/迭代/区域、依赖就绪、首块/稳态服务区间、各资源消耗和完成。
服务区间只是流体模型的份额；不会画出不存在的 warp/PASM 时间线。
`--trace-cta` 只筛选输出，所有 CTA 始终参与仿真。trace 流式写出，不保留事件历史。

2026-12-01，在同一 WSL 宿主进程环境下，用当前 `gemm4096.json` 和默认 PPU 配置，
完整 grid、冷启动解析、均输出 CTA 0 trace，重复两次的记录如下。
这是 Python 原型的总运行成本，未调用原生 warp 模拟器。

| 指标 | 第一次 | 第二次 |
|---|---:|---:|
| 解析与验证 | 0.0242 s | 0.0262 s |
| 仿真与输出 | 42.0432 s | 43.5833 s |
| 进程峰值 RSS | 23,461,888 B | 22,413,312 B |
| 输入工件 | 4,655 B | 4,655 B |
| 完成的区域实例 | 264,192 | 264,192 |
| 峰值驻留 CTA / 区域 / 服务作业 | 234 / 936 / 468 | 234 / 936 / 468 |
| 事件推进次数 | 19,947 | 19,947 |
| 模型预测 | 2,397,912.449958 cycles | 2,397,912.449958 cycles |

工作量为 `2*4096^3 = 137,438,953,472 FLOPs`，模型分型计数 16,777,216，
但没有实例化这些分型。最终 C 写回 67,108,864 B；HBM 总服务字节 2,214,592,512 B。
CTA 0 trace 的 SHA256 两次均为
`e110f4277fbe95590df5de3a22498363af6f85669d29864c922267e69aa2a62d`。
报告包含 input/profile/implementation SHA256；实卡误差和相对旧 split-K 模型的误差均未测量。

原始本机报告为 [第一次](../../region-validation/gemm4096-final.json)、
[第二次](../../region-validation/gemm4096-repeat.json)，仓外链接在远程仓可能不可用。
仓内示例与命令可重现输入和口径。52 项 CTest 回归通过；最终新增模块的 14 个 Python 测试、
安装目录下默认配置发现与入口运行也通过。

## 自动 TIR 接入与回退边界

检查归档 `gemm_splitk_4096/ir/gemm_splitk.json.gz`：序列化对象有 675 个节点、10 个 `tirx.For`，
所以结构化 device TIR 本身很小；膨胀发生在 adaptor `Block.walk` 展开和原生 grid 实例化。
这些循环仍可作为结构入口，但检查到的前四个 loop annotations 为空。
现有 `TIR` 能读取 buffer、线程/grid、动态 TSM 和 target，不能据此声称已经恢复了原始 tile/行与合法流水证据。

`gtsim_region_tir.py` 在 `Block.walk` 前分析；测试禁止调用旧 `Node/build_block`。
支持规则仿射范围、有限 residue 周期、向量表达式、AllReduce、swizzled fragment load、
已知编码 MMA、AIU commit/wait 和 FP32 atomic。不按内核/算子名分支。
外层参数化、内层仅有界枚举几何域；不展开完整 grid 或整个 K 循环。

RAW/WAR/WAW 按实际区间建立；未初始化寄存器、写只读参数、越界/溢出、非单位循环步长和未知标志拒绝。
AIU 生产者在显式 wait 后才能被消费/覆盖，CTA barrier 不替代搬运完成；退出时残留异步请求拒绝。
重复的全局访问用区间和访问重数 `repeat` 表示；TSM 重复读取保留实际端口字节。
`logical_bytes:*` 记录每线程逻辑载荷，`requested_bytes:*` 记录同一 warp 子操作内地址合并后的
有效请求字节。不同 warp/指令对相同地址的访问不会被整体去重。运行器为每一轮重复请求
重新查询缓存，保留重读命中与重复 atomic 更新；不靠重复创建 DAG 节点记录重数。
临时寄存器采用静态分配加保守同时存活上界，不虚构 spill。
`gtsim_region_pipeline.py` 重新求值有界参与域的地址几何，验证各子块的成本一致、
工作量/端口服务量守恒，且不同子块之间不存在 RAW/WAR/WAW。通过证明的相邻区域保留
首块操作依赖并合并稳态服务量；同一 FU 的服务相加，不同 FU 在统一资源预算下重叠。
这包括逐元素分支汇合，以及实际 GEMM 的 TSM fragment load→MMA。
参与线程的分组只是数据分区依据，不创建 warp 节点或 warp scheduler。
通过证明的缓存 load→逐元素或 Cube 链使用 `chunk_stream` 的逐块就绪。
barrier、最终横向规约、async wait 及无法证明的分区仍保留完成边界。
报告的 `analysis.streaming_regions` 给出成员与依据，`conservative_boundaries` 给出剩余边界。

参数化循环按实际平移地址检查跨迭代 RAW/WAR/WAW，添加复用前释放和累加反馈边，
并把上一轮最后一个 CTA barrier 后的同步尾部连接到下一轮首个 CTA barrier。
普通 barrier 不隐式等待 AIU；通过证明后设 `window_kind=software`，`window` 只是枚举批次，
不限制活跃迭代。证明超界则明确标为 conservative 并报告串行原因。
不规则循环或无法参数化的 async group 使用有界的 tile 语句展开，不直接猜测双缓冲。
自动单/双缓冲循环回归验证：同样工作量，双缓冲恢复合法重叠，加入 CTA barrier 后重新受同步约束。

`cta.register_budget_kind=tir_estimate` 使用 `min(原始估值, CU容量)` 做驻留扣减，
逻辑 allocation 检查仍使用原始预算；报告原始值、生效值、容量和封顶状态，不生成 spill。
`explicit/backend` 预算不封顶，TSM、warp、block 限制仍独立检查。

直接入口现在支持整数/布尔控制、尾块掩码、Select/短路条件、向量局部绑定、packed dtype、
共享成本表中的特殊函数、generic/swizzled ldmatrix、已知 MMA 编码、规约和按 warp 归属的
异步 commit/wait。未知 intrinsic、缺失实际路由/长度/掩码、未初始化值仍不生成预测。

`gtsim.region.family.v1` 保留紧凑的源 TIR、实际输入与选定 kernel；遇到非仿射的 grid 轴时，
只对该轴递归划分区间，其余轴和规则循环保持参数化。每个叶子都是直接 tile 提取，
最多缓存 16 份已编译模板；完整 grid 的每个域必须通过校验才报告 `validated`。
运行时各 CTA 按所属域使用独立寄存器/TSM/warp 驻留预算，全设备缓存和 NoC 继续共享。
不采用“先展开 warp DAG 再合并”，也不把 `--fallback fine` 的成功计为 tile 覆盖。

命名的部分 barrier 目前保守汇合 CTA 同步前沿；部分 warp 的 wait 保守等待整个搬运区域，
但仍逐 warp 检查是否有遗漏的异步完成。报告保留这些近似，不声称恢复精确的 warp 排程。
某些大控制域的分析仍可能较慢，有限循环展开并不保证模板数与所有循环长度无关。
覆盖审计和最新修复证据见 [ISSUE 11 §16](issue/011-tile-region-roofline-model.md#16-覆盖扩展与本轮修复2026-12-01)；此前的 2/31 是旧版本快照。

| 阶段 | 本分支状态 | 后续工作 |
|---|---|---|
| TILE-01 | v1/v2 协议、稀疏范围、别名/缓冲/依赖检查 | 部分输出事件需拆区域 |
| TILE-02 | 共用 profile 的通用成本和流体运行 | 复杂内部流水与实卡校准 |
| TILE-03 | 结构化 TIR 自动提取和显式整例回退 | 未证明控制/布局扩大覆盖 |
| TILE-04 | 有效字节缓存、NoC、背压、atomic、occupancy | 与原生内存时钟不等价，需实卡校准 |
| TILE-05 | 自动参数化循环、有界活动状态、事件推进 | 完整运行性能见本轮验收记录 |
| TILE-06 | 结构/守恒测试、细粒度对照、覆盖审计、离线 HTML | 同实现实卡数据尚缺 |

未校准参数单独体现在报告 limitations、输入 assumptions/evidence/source 和现有配置 source 中。
不把原型完成解释为 ISSUE 11 整体验收完成。

## 复审前完整运行记录（2026-12-01，历史配置与历史边界）

完整证据及 SHA256 见 [验收数据](benchmarks/issue11-region-results.json)。下表为真实归档
`gemm_splitk_4096`，M=N=K=4096、split_k=4、完整 4096 CTA，默认 PPU 配置，冷启动解析，CTA 0 trace。
两次均使用 C++ 区间缓存；区别是请求恢复和几何编码复用优化。运行期间有其他测试进程，非隔离宿主基准。

| 项目 | 优化前 | 优化后 |
|---|---:|---:|
| TIR 分析与验证 | 16.482 s | 13.585 s |
| 仿真与 trace 输出 | 858.605 s | 509.117 s |
| 峰值 RSS | 77,033,472 B | 75,874,304 B |
| 区域工件 | 68,974 B | 68,974 B |
| 预测总周期 | 3,927,186.712519 | 3,927,186.712519 |
| 计算结束周期 | 3,890,212.216519 | 3,890,212.216519 |
| 最终存储 drain | 36,974.496000 | 36,974.496000 |
| 模型事件 | 3,168,836 | 3,168,836 |
| 活跃 CTA / 区域 / 服务作业峰值 | 234 / 2340 / 424 | 234 / 2340 / 424 |

完整工作量为 137,438,953,472 FLOPs，16,777,216 个编码 MMA 分型，保存 12 个区域模板、14 个操作模板。
总周期、每资源服务量、缓存/搬运统计、活动状态数及完整 CTA 0 trace **逐项/逐字节一致**。
本次宿主仿真阶段约缩短至原来的 59.3%，但依然需要约 8.5 分钟，不能称作秒级仿真已完成。
进一步提速的主要对象是 Python 中约 317 万次事件的状态推进，而不是继续改变算力或带宽参数。

54/54 项 CTest 通过；区域相关测试覆盖 16 项公式/协议、17 项缓存/入队、7 项实际 TIR/回退检查。
实际 TIR 的读写量、TSM 字节、MMA 分型和源请求数与旧小例构图独立核对。
初次完整 Python 运行因正负大数相减触发守恒检查未通过，未计入验收；
已改为比较包含动态服务的正总量，后续完整运行通过，没有删去工作量或放宽容量。

另有归档 LLC inflight=1,000,000 的敏感性 profile 运行约 1159.338 s（Python 缓存），
本区域模型的结果与默认配置相同：其入口额度取 queue depth 与 inflight 的较小值。
这明确反映了“整条路径容量保守预约直到完成”的近似；不把 1,000,000 认定为硬件容量，
也不把这次不同 profile 的运行用于严格宿主加速倍数比较。

旧细粒度全量结果约 1545.19 μs，新区域模型约 3020.91 μs，相差约 +95.5%。
两套模型的完成边界、请求窗口及内部流水近似不同，需继续对齐/校准；旧结果与公开 CI 耗时都不是这里的硬件真值。
因此，本轮完成的是具有明确支持范围的软件主路径及验收闭环，不代表全部 DeepSeek 内核覆盖或硬件精度已验收。

## v2 内存与事件运行口径

普通访问走 KVD→L2→LLC→HBM；AIU 走 L2→LLC→HBM 后服务 TSM。
缓存按有效字节查询、分裂区间和 LRU 替换，不引入 cache-line rounding。
KVD/L2 写穿，LLC 按实际写入范围分配，不对未写字节做 RFO。脏逐出和最终 drain 写回 HBM。
重读等待未完成的脏写回，新旧重叠写回保持顺序；读写/atomic 范围锁直到写入确认。
LLC 写回有独立字节预算，填充前预约最坏逐出量，不能越过容量后再补记。

LLC NoC 均分活跃 CE、再分方向，同方向最早 ready 优先；方向限速后重新分配剩余预算。
其他端口遵循实例共享预算，L2 写同时受聚合带宽和写方向上限约束。
每操作 `request_bytes` 来自 TIR 请求：普通访问为向量字节/线程 × 参与 warp 线程数，
AIU 为每次 warp command 的矩形字节数。16B/thread 对应 512B/warp，FP32 atomic 对应 128B。
这不是 LSU 内部子操作宽度，也不是物理 transaction 解码。
聚合请求消耗 `ceil(bytes/request_bytes)` 个额度；手写未指定时用声明的 `request_quantum_bytes`。

请求先取得地址顺序锁，再仅在实际经过的层级申请额度。KVD 命中不申请 L2/LLC，
部分命中仅为 miss 字节申请下层额度。有限额度在各实际访问层分窗，而不截断整条路径。
缓存填充分批仍受真实容量和 LLC 写回缓冲预算约束，但宿主几何分批不重放 HBM/NoC 延迟。
KVD/L2 使用写穿，不把其写回缓冲配置当作普通读请求的窗口上限；LLC 脏写回预算仍独立生效。
`admission_chunks` 现在统计各缓存层访问窗口，不是顶层请求数；后者仍为 `requests/source_requests`。
没有 MSHR 合并，同时 miss 可重复取字节；聚合访问次序不同于逐 warp 请求；内存时间连续而非离散 tick。
这些都会影响预测，不应把新区域模型称为仅优化宿主速度、保持旧预测不变。

默认配置标记 `memory_concurrency_policy=relaxed`，LLC/L2/KVD 的 inflight 与 queue depth
六个键均为 1,000,000；这只是临时放宽的场景参数，不是实测硬件容量，也不是数学上的无限。
指定其他 profile 时仍尊重其中的数值，未声明策略的历史配置标记为 `finite`。
报告 `memory_configuration` 包含加载路径、SHA256、各层两个限额与生效最小值。
放宽额度不修改带宽、缓存/写回容量、NoC、地址锁或 CTA occupancy。
基础混合访问回归把额度再增大十倍，验证周期、字节、缓存和服务量不变。

统一的 `dependency.<成本键>=标称工作量 有效依赖间隔 来源` 描述已校准链间隔。
新入口仅转换结果 tail，保持物理服务量不变；BF16 MMA 的同一结果间隔也用于 K 递推。
当前包含 SHFL=6、BF16 MMA=10、FP32 FMA=4 cycles，来源及待确认状态逐项保留。
旧细粒度运行器已有离散取整与唤醒，读取这些元数据时不再次叠加延迟。
未校准的 dtype/操作仍使用原有暂定 tail，不给每条边统一加一周期。

服务时钟按相互竞争的资源组件维护，只有成员/份额变化或本组件完成时更新。
无关资源事件不遍历全部作业。扫描版 `Simulator(..., event_strategy="scan")` 保留作为参考，
对比区域 ready/complete、资源消耗、缓存字节和总周期。NoC 全局方向仲裁始终保持一个组件。
向上舍入必要的一个 ULP，避免以 epsilon 删除未完成服务。trace 服务区间可能稍后结算，应按 cycle 排序。

缓存区间热点另有 `src/region_cache.cpp` 的 C++ 实现，ABI 仅提供 probe/fill/invalidate 与诊断快照，
不调度 warp，也不改变容量、LRU/dirty 规则或预测公式。Python 参考实现保留。
CMake 构建 `gtsim_region_cache.so/.dll`；仓库运行可加
`--cache-library build/gtsim_region_cache.so`，安装后自动发现同目录库，`--python-cache` 强制使用参考版本。
报告记录实际 backend 和动态库 SHA256。
随机区间测试逐操作比较命中、逐出、LRU 顺序、脏字节和容量；实际 TIR 与多 CU atomic 测试对照完整报告/trace。
该宿主实现优化与前面区域模型相对旧细粒度的近似差异是两回事。

入队等待按实际容量资源和请求额度分桶，以原始 FIFO ticket 合并可参与竞争的队首。
不同额度保留“小请求可以越过仍放不下的大请求”的规则；地址冲突等待具体锁持有者，
不阻塞其他地址。释放容量/锁后才唤醒，不重复检查整队。`admission_strategy="scan"` 保留为对照。
600 个随机到达、混合容量和地址冲突请求逐次比对发射顺序与时间；实际 TIR 另对照区域边界、流量和总周期。
请求几何是不可变字节范围，缓存 byte count 和 C ABI 编码，跨层查询/填充复用，不反复打包相同范围。

## 审计与离线流水图

```sh
python3 scripts/gtsim_region_audit.py --case-root tests/cases/alibaba_tilelang \
  --output build/region-coverage.json
# 单独核对已有细粒度成功记录的覆盖度；不是过滤后声称整个语料都成功
python3 scripts/gtsim_region_audit.py --case-root tests/cases/alibaba_tilelang \
  --passed-only --timeout 900 --output build/region-fine-passed-coverage.json
python3 scripts/gtsim_region_audit.py tests/data/tilelang/aiu_on.json.gz \
  tests/data/tilelang/aiu_off.json.gz --max-ctas 128 --fine-sim build/gtsim_ir \
  --output build/region-comparison.json
python3 scripts/gtsim_region_report.py \
  --run 'AIU on' build/aiu-on.json build/aiu-on.jsonl \
  --run 'AIU off' build/aiu-off.json build/aiu-off.jsonl \
  --audit build/region-coverage.json --output build/region-traces.html
```

默认审计仅验证，不运行大 grid；`--max-ctas` 限制允许完整模拟的用例，不裁小 grid 冒充全量。
对照使用同一 profile、显式相同的 CTA register budget。HTML 内嵌报告、trace 和审计，无外部数据/CDN。
色条是资源服务、灰线是区域就绪至完成，含等待，不是 warp/PASM 或实卡流水。

复审前小例相对细粒度的预测差异约 -39% 至 +48%；AIU on 为 4396.64 对 4153 cycles，
AIU off 为 5268.968 对 8664 cycles。缓存路径的串行 latency、聚合服务/反馈、保守完成边界和窗口均有影响。
细粒度不是硬件真值，没有拿不同实现的公开耗时拟合。实卡误差保持未提供。
校准需固定源码/SDK/编译器版本、shape/dtype/layout、编译参数、profile/input hash、冷热状态和计时边界，
记录多次实测分布。尚待校验：outstanding、替换/合并、方向仲裁、结果延迟、归约、AIU、低精度/SFU 和真实 spill。
