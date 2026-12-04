# TileLang 双层 IR 接入

新入口面向 `--model basic` 的微架构探索。主语义快照位于 **PPU LayoutInference 之后、
ReducerPlanAndMaterialize 之前**，比最终 device TIR 更适合直接表达 tile、归约轴、
reducer epoch、流水首尾和缓冲槽。后续编译信息负责补充实现属性；不会再构建一份 warp DAG。

## 使用

在已有 TileLang 主机编译环境中准备一个 Python 文件，提供
`make_prim_func(**bindings)`，返回完成静态绑定的 PrimFunc。一次导出调用产生一个自包含输入包：

```sh
python scripts/gtsim_tile_export.py my_kernel_factory.py kernel.bundle.json \
  --bindings shape.json --pass-configs passes.json
```

`shape.json` 是工厂函数的参数；`passes.json` 是真实编译选项，例如
`{"tl.disable_aiu_lower": false}`。也可以从 Python 调用
`gtsim_tile_export.export(prim_func, output, pass_configs=..., bindings=...)`。
这里只执行主机 lowering，不调用 SDK 生成机器码，也不运行设备。

仿真环境不需要 TileLang、TVM 或 SDK：

```sh
python scripts/gtsim_region.py kernel.bundle.json --arch ppu15 --model basic \
  --report report.json --emit-region regions.json --trace trace.jsonl --trace-cta 0

python scripts/gtsim_region.py tests/data/tile_bundles/softmax8x1024.json.gz \
  --report softmax.report.json
```

CLI 自动识别 `gtsim.tile.bundle.v1`，报告 `frontend=tile-bundle`。
现有 device-TIR 输入仍走原来的前端；显式区域输入保持兼容。
包内的静态绑定不能再通过 `--inputs` 替换；新 shape/编译选项必须重新导出。
来源关联失败不会静默回退到 warp 模型。

## 输入协议与关联

包中保存四个同次编译工件：语义快照、归约物化后、LowerTileOp 后和最终 device IR。
保留完整序列化对象及布局 metadata，不解析省略 metadata 的展示文本。
同时记录编译器提交、PPU pipeline 文件哈希、目标、编译选项、静态参数、kernel、
实际 pass 顺序、各工件哈希和整体完整性校验值。校验值用于发现误混合/损坏，不是签名。

- 每个语义 store/intrinsic 获得 `gtsim.origin` 标记，由编译 passes 携带到后续 IR。
  每阶段记录一个来源 ID 对应的全部语句引用，因此展开后的多个实例不会各算一份语义工作量。
- buffer 的来源对象与该阶段 IR 在同一对象图中序列化。共享 Var 身份直接关联；发生类型
  lowering 替换时，仅允许通过**唯一且完全相同的操作来源 ID + 读写角色集合**建立替换关系。
  不按变量名、源代码行号或语句位置猜测。无法唯一关联时，缺少物理映射的访问会明确拒绝。
- 最终 `handle_add_byte_offset` 及 allocation 提供共享存储合并后的基址和偏移。
  shared layout 另导出显式变量引用与线性化坐标公式，按逻辑 tile 的有界几何映射到实际字节。
  不能把 swizzle 当成普通线性数组，也不能简单累加逻辑 shared buffer 的容量。
- 目前限定已核查的 `cd65f13dbffffef1d72fed6620c74886cb1ab877` 和 pipeline 指纹。
  变更编译器需要重验 pass 语义及来源保留，不能只改允许的版本字符串。

导出器通过作用域内的 Python pass factory 包装附加标记，结束/异常时恢复原对象。
同进程导出调用串行化；不要在该进程的另一个线程同时编译，批量任务可使用独立进程。
七个探针的最终 IR 去除来源标记后，与未标记编译产物结构等价；这项验证不是硬件精度证明。

## 构图与计费

- Copy 保留显式多维区域、dtype 和有效字节；AIU 从最终 IR 的同来源实现决定，走 L2 路径，
  普通搬运走 KVD。shared 读写仍有 TSM 服务。commit/wait 保留完成依赖，不收固定命令成本。
- GEMM 使用语义 M/N/K、输入/输出 dtype 和累加依赖；读取操作数后按既有 Cube shape/peak
  计费。数据转换按语义 cast/copy 的类型变化计费；若底层 MMA 类型不同且没有转换补充规则，
  明确拒绝，不静默沿用上层类型的算力。
- 并行表达式按逻辑元素域计算。证明同索引且跨分块无别名的 add→exp→mul 可以流式合并；
  跨索引递推保留依赖。当前基本分块为 128 个逻辑元素，工作量取整校验不通过则不合并。
- 普通 reduce 按实际归约轴、逐输出行构图。算术量按语义范围计算一次；底层 AllReduce
  只补充 SHFL/TSM 通信，不重复收费算术。相同物理 workspace 的行/操作保留复用顺序。
  行上的后续逐元素计算不需要等待所有其他行的归约。
- reducer_init/update/finalize 保留整个 epoch，finalize 等待所有迭代的贡献。
- fill/reducer_init 的非恒定值与逐元素/reducer_update 共用表达式分析器，保留 global/shared/
  fragment/已绑定值的读取、算术、转换和依赖。初值按每次语义调用求值一次，再广播到整个 tile，
  不按目标元素数重复收费输入。例如 `fill(data, S[0]+1)` 计 4 B FP32 读取、1 次加法和目标填充。
  常量填充不虚构输入流量；显式绑定值复用，独立表达式出现分别求值，不隐含跨操作 CSE。
- reducer 的可选初值在 init 处捕获；按已核对的编译器接口，在 finalize 时每个逻辑输出合并一次，
  不按更新轮次、分块或线程复制。省略初值使用归约单位元，不增加这项合并。
- 已识别 tile op 还要通过参数数量、静态控制/几何和类型检查。未知值表达式、GEMM barrier/
  扩展操作数协议等明确诊断，不能因操作名已知而忽略剩余参数。诊断包含语义来源 ID。
- FP4 两个逻辑值共用一个字节，按有效字节并集收费；广播也不按逻辑消费者数量重复收费。
  多个不同语义访问仍分别进入缓存/带宽模型。这是 tile 有效字节模型，不是实际机器请求统计。
- 长循环优先提取 residue period。若所有可写 allocation 的几何在周期后固定，距离一的
  复用边可以传递地约束任意循环次数，无须因为次数超过 64 就强制 `window=1`。
  全部 CTA 仍参与容量、缓存及共享带宽竞争，不做单 CTA 外推。

报告 `analysis.boundaries` 区分 `algorithm`、`physical_reuse`、`analysis`。
算法归约边界、workspace 复用与分析未覆盖的聚合边界不能混为同一种硬件限制。
`analysis.implementation`、`origin_associations`、`compiler_provenance` 可追溯每项物理补充。

### 迭代就绪与软件批次

已证明循环依赖的 phase 使用 `window_kind="software"`。此时 `window` 仅为宿主机枚举批次，
运行时在同一模拟时刻处理全部就绪域；改变批次不会改变请求参与竞争、缓存访问或完成时间。
前驱完成域用区间集合记录，支持乱序完成、带距离的循环边和跨 lane 汇合。未就绪迭代不建立
RegionState；已完成状态及时回收。真实 buffer 复用、递推、归约及 phase 完成边界仍然约束执行。

手写输入可指定 `window_kind="semantic"` 表达真实的有界流水计划；省略该字段保持旧语义。
自动分析不能证明的循环标为 `conservative`，保留 `window=1` 并报告原因。软件批次即使为 1，
也必须通过跨迭代别名/复用检查。旧的自动生成 region 文件没有这一分类，需从 IR 重新生成；
不能仅凭文件中的注释猜测旧窗口是否代表真实约束。

参数化状态不等于所有输入都具有常数内存：全部独立工作同时就绪时，实际在途 job、缓存请求
及其状态仍随真实并发量增长。没有引入固定大窗口，也没有恢复 warp/指令级 DAG。

## 容量口径与支持边界

TSM 使用最终实际 allocation/offset，逻辑 buffer 可以复用同一片物理空间。寄存器目前采用
最终 device local 数组字节之和乘线程数，并以含标量绑定的语义存储足迹作为一致性下界，这是**分配估计**，不是 SDK 的物理寄存器数，
也不包含所有标量临时寄存器、精确活跃区间或 spill；报告明确记录来源和限制。

当前支持可证明几何和来源关系的操作集合。历史算子的覆盖清单与验证口径见 [双层 IR 覆盖回归](tile-bundle-coverage.md)：

- 形状在导出时绑定。只读整数张量可在导入时提供，用于稀疏索引、变长边界和条件专门化；不允许导入后改写已编译的标量形状。
- 支持复合并行语句、sum/max/min/absmax/abssum、类型转换及 clear=False 累加。低层规约通信可由多个有序阶段组成；不同克隆实现不一致时仍拒绝。输出行划分目前支持最多一个非归约轴。
- AIU/cp_async 的长循环在不能证明跨迭代 group 状态时采用有界的顺序展开，保留 commit/wait 和缓冲复用依赖。支持此路径不意味着构图始终为常数成本；复杂循环仍可能较慢。
- 多 kernel 编译包按 `--kernel` 显式选择设备子核；通过 origin 集合确定对应语义 launch，并通过逐 launch 的 buffer 角色签名映射中间全局张量。不会自动把多个 kernel 合成一个 CU 时间线。
- 跨阶段融合若不能保留完整操作来源，或 buffer 替换的角色签名有歧义，会拒绝；尚无任意
  N:1 融合的通用来源重建。不把模糊匹配当作来源证据。
- shared 布局中的动态平移需要 residue 证明；大于 65536 元素的布局/并行几何也会明确拒绝。
- 聚合 copy/GEMM、部分跨 phase 边界仍可能保守。行间/分块流水是探索模型的允许调度，
  不是编译器或实机已经采用这种调度的证明。

上述未覆盖项不会静默预测。四类基础硬件参数和动态共享服务模型保持不变，本改动完善的是
输入语义、依赖、工作量和实现属性，不恢复 warp scheduler 或指令级固定开销。

## 验证

`tests/region_bundle.py` 使用十二个真实编译包：BF16 GEMM AIU 开/关、8×1024 softmax、
跨四轮 reducer、FP4 expert GEMM、逐元素链及共享存储递推。检查公式工作量、有效字节、
物理容量/复用、来源与 metadata 诊断，并禁止调用完整 device/warp 构图入口。
新增五个包覆盖表达式填充、带初值归约、shared/fragment 初值和参数化循环填充。
专项共 16 项；软件批次及依赖域另由 `tests/region_frontier.py` 的 10 项回归验证。
最终当前工作区全套 CTest 62/62 通过，156.49 s（含原有 ISSUE 12 未提交测试）。

测试输入及来源见 `tests/data/tile_bundles/README.md`。完整算例的测量记录见
`docs/benchmarks/issue13-dual-ir-results.json`；测试通过不等同于真机精度校准。

下面是软件窗口修复前的历史测量，保留用于追溯；当前测量见
[窗口与初始化修复记录](benchmarks/issue13-frontier-results.json)。
当时专项 11/11 通过，全套当前工作区 CTest 61/61 通过。完整 FP4 expert GEMM 使用 144 CTA：
构图与校验 6.98 s，仿真及 CTA 0 流水/progress 输出 312.11 s，峰值 RSS 449,789,952 B。
区域工件只有 36 个模板，循环及 CTA 在运行时惰性实例化；运行期峰值活跃区域为 36,864 个。
服务器为共享 Kunpeng-920，采用现有 native 字节缓存。单独的新鲜编译进程约 22.30 s、
峰值 RSS 631,181,312 B，包含 TileLang 导入、工厂构造、lowering 和输出。
这些记录不是隔离的跨模型速度对比；没有宣称所有大矩阵的仿真速度问题已解决。

窗口修复后完整 FP4 仍为 171296.346079 cycles（131.766420 μs），144 CTA 全部完成。
构图/校验 7.22 s，仿真与输出 226.60 s，峰值 RSS 431,210,496 B。运行期真实依赖限制了并发，
本例预测不受旧窗口影响；不能据此否认独立读取反例中的限流问题。
