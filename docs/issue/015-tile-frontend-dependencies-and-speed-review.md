# ISSUE 15：Tile 前端依赖与执行域复查、速度优化验证

日期：2026-12-02。状态：两项前端问题已确认并修复；真实编译包、完整回归及速度对照已通过。

## 1. 范围与结论

审查对象为 `E:\ppu\GTSim-ppu` 的 `feature/tile-region-model` 分支、提交 `6ab7e54`；速度对照基线为 `f5a83ea`。未混入工作区尚未提交的 warp 调度优化。

本轮包括寄存器计算链聚合、寄存器表达式提取复用、模板族结构准备复用、就绪前沿与完成状态扫描优化。已验证的用例中，没有发现这些优化改变计算量、存储竞争或最终预测时间；另外发现两处前端正确性缺口，详见下文。这不等于全部算子已经完成实卡精度校准。

两项反例是在归档 bundle 的语义 IR 上增加/变换表达式，重新计算包摘要后走正常编译与仿真入口。它们用于检查前端处理分支，**不是本轮重新调用 TileLang 编译器导出的生产算子**；保留的底层 IR 也不能作为新增语义的实际汇编证据。尚未确认现有官方性能对照算子触发这两项问题。修复验收应补充真实编译导出用例。

## 2. P1：按线程分支遗漏条件生产者依赖

位置：`scripts/gtsim_region_tile.py:1031–1037`（行号基于 `6ab7e54`），`TileExtractor.walk` 的线程相关 `IfThenElse` 分支。

### 2.1 触发方式与实测现象

概念代码：

```python
gate = I[tx % 2]
if gate > 0:
    B[tx] = 1.0
```

反例显式提供索引数组 `I=[1,0]`，128 个线程中有 64 个进入分支。提供数组值用于确定访问域，不意味着该数组读取在模拟执行中已经完成，也不是要求加入功能仿真。

当前实现按线程计算条件并选择参与者，但没有把条件值的读取/生产节点加入分支内操作的控制依赖。条件求值过程中记录的读取，后续进入语句提取时被重置；分支内只写常量时也没有数据边能够补回这个依赖。

复现中的关键时间：

| 节点 | 含义 | ready | complete |
|---|---|---:|---:|
| r0 | 读取并绑定各线程的 gate | 0 | 438.14940625 cycles |
| r1 | 条件内的常量 store | **0** | **142.125 cycles** |

`r1.depends=[]`，因此 store 在条件输入尚未返回时已经完成。后面保留的原始 fixture 操作用于维持归档 origin 结构；问题证据是上述新增片段的依赖和时序，不是整段修改后程序的实机耗时。

### 2.2 通用修复要求

- 统一普通分支、逻辑并行域分支、显式线程分支对条件生产者的处理。
- 条件涉及 BufferLoad、BoundValue 或其他有存储来源的值时，提取其参与域、计算及输入依赖，将条件控制节点传递给对应的分支体。
- 保留线程掩码与分支参与者，不能用等待所有历史节点的全局 fence 代替实际控制依赖。
- 仅由编译常量或 `threadIdx` 算术决定的条件，不应额外制造真实访存或固定时延。

验收：

- [x] 常量 store、计算、atomic 等分支内操作均不得早于条件生产者完成。
- [x] 覆盖内联条件、Bind 条件、嵌套分支、不同线程子集及不同输入完成时间。
- [x] 验证纯编译常量条件仍可消去，不产生额外硬件成本。
- [x] 新增真实编译包及相应依赖/时序测试。

## 3. P2：Bind 绕过逻辑域与显式线程域的参与映射检查

位置：`scripts/gtsim_region_tile.py:538–541`，并结合 `execution_environments`（187–208）和 `bind_domain`（232 起）检查。

### 3.1 触发方式与实测现象

在逻辑 `T.Parallel` 域里引入使用 `threadIdx.x` 的访问时，需要证明逻辑元素与物理参与线程的对应关系。普通赋值入口会调用 `execution_environments` 检查，但 `parallel_body` 的 Bind 入口直接调用 `bind_domain`。

概念对比：

```python
# 内联写法：无法证明映射时会明确拒绝
for row, col in T.Parallel(2, 128):
    B[row, col] = (A[row, tx] + scale) * 2.0

# 引入临时变量后：当前却接受并默认使用线程 0
for row, col in T.Parallel(2, 128):
    x = A[row, tx]
    y = x + scale
    B[row, col] = y * 2.0
```

对 `bound_parallel` / `bound_inline` 归档输入替换同一访问的列索引后：

| 写法 | 当前行为 |
|---|---|
| 内联 | 拒绝：`mixed logical/thread domain requires an explicit participant mapping` |
| Bind | 接受；上下文默认取线程 0，全局读取统计仅 **12 B** |

12 B 包含两行各一个 FP32 的访问以及一次 4 B scale 读取。这里不能在缺乏映射证据时直接规定正确搬运量应是多少；缺陷是**同样需要参与映射证明的表达式，仅因引入临时变量就绕过检查并给出成功预测**。

### 3.2 通用修复要求

- 为 Bind、内联表达式、条件求值及有副作用 intrinsic 使用一致的执行域解析与验证规则。
- 临时变量必须携带来源域/参与映射证据，不能只把采样结果包装成 BoundValue，丢失其线程相关性。
- 无法证明混合域映射时统一明确拒绝；有证据时按实际映射聚合工作量和数据来源。
- 不按算子名、变量名或某种临时变量写法特判，也不统一乘 CTA 线程数。

验收：

- [x] 内联与 Bind 写法的接受/拒绝行为一致。
- [x] 支持的写法在字节量、计算量、生产者依赖上等价。
- [x] 覆盖多级 Bind、嵌套 Parallel、条件子域及显式参与映射。
- [x] 补充真实编译导出用例，确认编译器是否保留被检查的写法。

## 4. 速度优化独立验证

使用两个提交的隔离快照，在同一台本地 Windows/WSL Ubuntu、x86_64、Python 3.12.3 下运行；Release 构建，共用相同 native interval-cache 库、归档 bundle 和硬件配置。没有关闭动态 HBM、LLC/NoC、L2、KVD/TSM 资源竞争。

### 4.1 正确性验证

- 完整 CTest：**64/64 通过**（tile-region 12 项及其他 52 项分组执行）。
- 额外 **48 组**聚合前后对照：不同粒度、不同链长、中间消费者及 1/4/40 CTA 竞争，工作量、组件服务量、最终周期和观察者完成时刻一致。
- mHC pre-GEMM 单 CTA：区域数 **4516 → 484**；两版均为 **51906.168 cycles**；计算量、完整 memory_stats、组件服务量和寄存器预算一致。
- 聚合会删除内部完成事件，故不宣称聚合前后原始完整 trace 哈希相同。

### 4.2 本机耗时

| 范围/阶段 | f5a83ea | 6ab7e54 |
|---|---:|---:|
| 完整单 CTA：提取/构图 | 174.440 s | 15.647 s |
| 完整单 CTA：Program 校验 | 2.497 s | 1.141 s |
| 完整单 CTA：纯仿真 | 70.901 s | 0.651 s |
| 完整单 CTA：总用时 | 247.838 s | 17.439 s |
| 完整 64 CTA：提取/构图 | 本轮未重跑 | 31.701 s |
| 完整 64 CTA：Program 校验 | 本轮未重跑 | 1.347 s |
| 完整 64 CTA：纯仿真 | 本轮未重跑 | 35.949 s |
| 完整 64 CTA：总用时 | 本轮未重跑 | **68.997 s** |

完整算子 shape：2048 tokens、hidden=16384、token_block=32、hidden_block=256，共 64 CTA、30976 个区域；预测 **123777.410011 cycles / 95.213392 μs**。

上述为单次本机测量，期间存在回归测试等主机负载，不是隔离机器的多次统计，不外推为所有算子的固定加速倍数，也不将软件用时与预测硬件时间混淆。没有重跑完整旧版 64 CTA，不从单 CTA 比例外推完整算子提速。

## 5. 复现材料与完成条件

附带 [复查摘要](../benchmarks/issue15-review/review-summary.json)、两个最小前端探针及 [48 组聚合对照脚本](../benchmarks/issue15-review/check_aggregation.py)。探针使用固定归档 fixture，内部 IR 数字引用仅用于重现该版输入，不是建议给 adaptor 增加的特判。

在仓库根目录运行（不需要实卡或 SDK）：

```bash
python docs/benchmarks/issue15-review/repro_thread_condition.py
python docs/benchmarks/issue15-review/repro_mixed_domain.py
python docs/benchmarks/issue15-review/check_aggregation.py

python tests/benchmark_tile_speed.py --case mhc_pre_gemm --scope cta \
  --cache-library /path/to/gtsim_region_cache.so --output mhc-cta.json
python tests/benchmark_tile_speed.py --case mhc_pre_gemm --scope full \
  --cache-library /path/to/gtsim_region_cache.so --output mhc-full.json
```

探针将诊断 JSON 写入 `build/issue15-repro/`；它们记录观察行为，不将旧错误行为作为必须继续满足的断言。修复后应检查依赖时序和域验证行为，再补充正式回归测试。

- [x] 独立复查并保存上述证据。
- [x] 验证本轮速度优化在所测用例上保持模型结果。
- [x] 修复 P1 条件生产者依赖和 P2 执行域验证缺口。
- [x] 补充真实编译测试并重新运行既有回归与速度对照。

本次随 ISSUE 提交的 `result/` 两份 HTML 是此前已更新的离线流水/实测对照页面；本轮复查没有重新刷新页面的所有算子结果，也没有用这里的软件运行耗时覆盖硬件预测数据。

## 6. 修复与验收结果（2026-12-02）

两项问题均复现，已在 `gtsim_region_tile.py` 中修复：

- 普通、逻辑并行、显式线程分支及 block predicate 使用同一条件域处理入口。
  有存储来源的条件保留实际读入/计算与生产者依赖，并把控制节点传给对应参与者。
  只依赖常量或线程编号的条件仍直接筛选域，不额外加入访存、比较或固定时延。
- Bind 在别名复用、延迟表达式封装及实体化之前统一验证执行域；显式线程绑定保留每个
  参与者的寄存器槽位。线程无关的标量仍按广播值处理，不因处于线程掩码内就变成逐线程值。
  标量 atomic 和 reducer update 也使用同一执行域解析入口。
- 不使用全局 fence，也不通过统一乘 CTA 线程数来掩盖缺少映射的问题。

原 P1 探针修复后，gate 绑定在 **438.14940625 cycles** 完成，条件控制节点在
**439.14940625 cycles** 完成，条件内 store 随后才 ready；不再出现 store 在 cycle 0 发起。
P2 原探针的 Bind 和内联写法现在都以相同的 mixed-domain 原因拒绝。

补充了 [14 个真实编译包](../../tests/data/tile_bundles/issue15/README.md)：9 个按预期接受，
5 个无法证明混合域映射的反例按预期拒绝。导出后的 IR 未改写；真实 semantic IR 保留了
被检查的多级 Bind。7 项正式测试覆盖不同线程子集、内联/绑定条件、嵌套掩码、不同 HBM 延迟、
常量 store、计算、atomic、空分支、纯静态条件，以及逻辑域/显式线程域的字节量和来源依赖。

显式 Bind 与内联写法的工作量及数据来源相同，但已有区域划分允许不同程度的 load 重叠，
因此不要求它们的整段预测周期相同；验收检查实际生产者依赖与分支时序。

- 完整 CTest：**66/66 通过，140.02 s**。
- 完整 mHC pre-gemm 64 CTA：构图 **14.283 s**、校验 **1.372 s**、仿真 **36.765 s**，
  合计 **52.420 s**。未关闭动态存储竞争；这是同一共享远程主机的单次正常测量。
- 修复前后 mHC DAG 哈希和 **573,039 条事件**的轨迹哈希相同；除配置路径这一来源字段外，
  完整结果字典相同，profile SHA256 相同。预测仍为 **123777.410011 cycles**。
  此项说明无关算子保持原行为；触发缺陷的反例会按修复后的正确依赖改变时序。

机器可读证据见 [修复验证记录](../benchmarks/issue15-fix-results.json)。
复现：`python tests/region_domains.py`；真实编译导出命令见上述 fixture README。
