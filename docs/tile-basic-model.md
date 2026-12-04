# Tile 微架构基础参数模型（ISSUE 13）

`gtsim_region.py` 默认采用 `--model basic`，模型标识为
`tile-microarchitecture-basic-v1`。目标是比较微架构容量、通路、共享方式与峰值吞吐的影响，
不是复现指令发射、scoreboard 或所有编译器调度细节，也不保证是严格的硬件性能上界。
`--model legacy` 仅用于回放原有区域模型；warp 入口的执行语义保持独立。

新编译任务可以使用 [双层 tile IR 输入包](tile-ir-bundle.md)：在 LayoutInference 后、
归约物化前直接提取语义，最终 device IR 补充通路与物理分配。`gtsim_region.py` 自动识别
该输入包，下面的原有 device-TIR 命令仍保持兼容。两种前端的覆盖边界分别报告。

```sh
python3 scripts/gtsim_region.py tests/data/tilelang/aiu_on.json.gz \
  --report build/aiu-on-basic.json --emit-region build/aiu-on-basic.region.json

python3 scripts/gtsim_region.py tests/cases/alibaba_tilelang/gemm_splitk_4096/ir/gemm_splitk.json.gz \
  --cache-library build/gtsim_region_cache.so --report build/splitk-basic.json \
  --trace build/splitk-basic.jsonl --trace-cta 0 --progress build/splitk-basic.progress.json
```

## 四类参数及单位

所有数值仍来自 `configs/ppu15/device.cfg`，不另建硬件参数表。报告的 `effective_parameters`
提供规范化视图，列出单位、资源归属、来源、共享关系、增量延迟及不生效字段。

| 类别 | 输入与语义 |
|---|---|
| 容量 | HBM 全片容量、LLC 全片、L2 每 CE、KVD/TSM/寄存器每 CU；缓存采用有效字节 LRU，TSM 显式分配不能被替换 |
| 带宽 | 有效 B/cycle；HBM 的 GB/s 按 core MHz 换算。LLC/Fabric 共享全片预算，CE 读返回与写方向上限继续生效 |
| 搬运延迟 | 数据到达固定增量，单位 cycle，不含字节服务，延迟等待不占用带宽 |
| 计算吞吐 | Cube 为每 CU 聚合 FLOP/cycle；cost 表的 rate 为每 CU element-op/cycle，FLOP 数由每元素的 flops 字段转换 |

例如 FP32 add 的 128 element-op/cycle 对应 128 FLOP/cycle，FP32 FMA 的同一元素速率
对应 256 FLOP/cycle。两个操作仍竞争同一个 SIMD 资源。exp 竞争 SFU；显式 SHFL 保留
独立的 CU 交换吞吐，没有把同一份交换再次记作 TSM 搬运。未知吞吐继续以具名假设标明。

Cube 的 `tile_peak.cube.INPUT.OUTPUT` 是 basic 路径的峰值来源，现有 `cube.*` 只提供
`(m,n,k)` 分型。`Q=ceil(M/m)*ceil(N/n)*ceil(K/k)`，服务量为 `Q*2*m*n*k/peak`。
等效 II 由 `2*m*n*k/peak` 导出，不乘实例数，不使用旧 II、独立结果 L 或 operand-read 周期。
旧配置中的 II/L 继续供离散 warp 路径使用，不是 basic 路径的第二套有效限制。

Vector 保留实际执行 grain/padding；rate 和 grain 是不同含义。没有逐节点最低一周期，
没有额外计算 tail 或依赖唤醒收费。服务不足一周期可以使用分数周期。

## 搬运延迟口径

本轮没有新测量，也没有将旧数值冒充实测累计命中延迟。共享配置显式声明
`tile_latency_mode=incremental`，来源为 `unmeasured_incremental_stage_assumptions`：

| 参数 | 当前值（cycle） | 本模型含义 |
|---|---:|---|
| `dram_latency_cycles` | 300 | HBM 服务之后的数据到达增量 |
| `device_cache_latency_cycles` | 100 | LLC 服务之后的返回增量 |
| `fabric_latency_cycles` | 0 | Fabric 额外传播增量；尚无独立测量 |
| `local_cache_latency_cycles` | 30 | CE L2 服务之后的到达增量 |
| `kvd_latency_cycles` | 8 | CU KVD 服务之后的到达增量 |
| `shared_latency_cycles` | 30 | TSM 服务之后的到达增量 |

单通路为 `L + bytes/BW`；实际命中层决定访问路径。KVD 命中不进入 L2/LLC/HBM。
LLC 返回同时消耗共享全片预算与 CE 方向上限，不能把这两个带宽约束重复串行收费。
不同 chunk 的真实完成事件允许相邻通路重叠；没有证明分区的聚合访问仍保留完成边界，
不能无条件对整个路径取 max，也不能声称所有路径都已达到理想流水。

将来若输入端到端命中测量，需要先按其起止位置与数据规模转换成增量；本入口不把
累计值直接逐层相加。未声明增量口径的旧 profile 在 basic 下明确报错，可用 legacy 回放。

## 明确取消的限制

- 缓存请求数、队列深度、请求 quantum 和 TSM 请求条数均不限制准入。
  `memory_configuration.limits` 为 null，策略为 unlimited，不使用有限大数替代。
- 回写队列字节额度取消。脏数据仍产生真实 HBM 流量；未完成写回保留地址版本冲突，
  最终完成包含全部回写。区间按缓存容量分批处理仅为存储表示操作，不收费、不重复收取 latency。
- CopyCommand 成本与 setup、计算 tail、同步固定周期、dispatch 周期取消。
  对应控制节点仍保留先后关系与执行次数。
- 固定 block 上限和 warp 槽位不限制驻留。CTA 只按寄存器/TSM 容量准入。
  寄存器超过单 CU 时收费为一整个 CU，报告 `capped=true, spill_modeled=false`；TSM 放不下直接报错。
- 不恢复 warp DAG、寄存器 scoreboard、cache-line 取整、bank conflict 或 spill 指令。
  聚合 TSM/缓存通路仍有有效字节服务，没有额外的 register-port 或逐 warp 搬运成本。

`delay`、`drain_cycles` 的旧固定成本不收费。明确声明的流式反馈仍从实际服务/到达路径推导
最小递推间隔，不能借由删除固定成本消除真实数据依赖。

## 保留的算法边界与限制

直接从 device TIR 提取区域，所有 CTA 的实际地址、缓存行为和共享资源竞争都参与运行；
未入驻 CTA 不分配完整运行图。完整 max/sum 归约、异步 wait、读写冲突和 buffer 复用仍保留。
当前前端在无法证明流水、复杂控制域或长循环携带关系时仍使用已报告的保守区域/phase 边界；
这是输入提取的近似，不是新增硬件峰值参数，可能影响绝对预测时间，尚待独立改进。

移除请求额度后，驻留 CTA 内可同时存在更多真实请求。没有用宿主机事件上限拖慢预测时间；
因此本次模型简化不自动意味着宿主机运行加速。每次报告仍记录实际构建、仿真与内存。
软件速度优化不能再次把宿主机处理批次变成硬件并发限制。

ISSUE 13 §13 修复了自动生成循环窗口的隐含限流：`window_kind=software` 按依赖完成域
在同一时刻释放全部就绪工作，批次大小不再进入硬件预测。显式 semantic 窗口、真实复用边和
归约边界仍然保留；无法证明的 conservative 串行边界单独报告。旧自动生成区域文件需重新导出。
下文历史测量早于该修复，不能直接作为最新运行时的预测；最新验证见
[软件窗口修复记录](benchmarks/issue13-frontier-results.json)。

## 验证

`tests/region_basic.py` 覆盖 Cube/Vector 公式、同资源竞争/异资源并行、搬运 latency 与服务分离、
内部事件切分、动态 CE 份额、旧字段改为零或极大值后结果不变、容量约束、冷 miss/后续 hit、
在途数据不可提前命中、回写流量和 Python/C++ 缓存后端对照。
`tests/region_coverage.py` 在新的默认 basic 路径运行 9 个扩展 fixture，并禁止 warp 构图回退。
旧依赖校准与背压测试显式采用 legacy，不能当作 basic 公式正确性的证据。

参数扫描可复测：

```sh
python3 tests/region_basic_explore.py build/basic-sweeps.json build/gtsim_region_cache.so
```

2026-12-02 的 6 个完整 fixture grid × 5 种参数场景已完成，详见
[30 组参数扫描](benchmarks/issue13-parameter-sweeps.json)。这不是完整 DeepSeek 网络部署的耗时。

| 用例 | 基线 cycles | 带宽 ×2 | 搬运 latency ×2 | 计算吞吐 ×2 |
|---|---:|---:|---:|---:|
| 纯计算 elementwise 链 | 258 | 258 | 258 | 129 |
| 多行纯计算 softmax | 2770 | 2770 | 2770 | 1385 |
| AIU 开启 matmul fixture | 4132.33 | 3852.73 | 7668.33 | 4113.83 |
| AIU 关闭 matmul fixture | 4933.52 | 4535.32 | 9025.52 | 4911.02 |
| FP8 GEMM fixture | 5167.32 | 4961.66 | 9709.32 | 5072.32 |
| mHC Sinkhorn fixture | 2920.53 | 2918.79 | 4978.53 | 2490.64 |

这些小 grid 的缓存/寄存器/TSM 容量翻倍未改变预测；单独的容量解析测试使用 128 B 重复读取，
64 B 缓存保留半份数据，HBM 总读取 192 B；256 B 缓存只读 HBM 128 B，后续命中。
因此容量影响通过实际命中/流量和驻留体现，没有加入任意的容量性能折扣。

纯计算链不受存储参数影响，吞吐翻倍后服务时间减半；小型访存 kernel 受当前假设的搬运
latency 显著影响。后者是需要后续校准的基础参数，不应被误解成已经验证的真机时间。

完整 4096³ split-K GEMM 的 4096 CTA 也已运行完成：预测 **1088.949508 μs**，包含最终回写；
峰值活跃状态为 234 CTA、3744 region、1872 job，原生缓存后端下进程峰值约 **181.3 MiB**。
构建/校验/区域工件输出 9.908 s，仿真与 trace/progress 输出 1349.924 s；期间并行过回归，
不是隔离的速度基准。这表明完整算例可以在新模型下完成，不代表软件速度问题已经解决。
详见 [完整验证数据](benchmarks/issue13-basic-results.json) 与 [ISSUE 13 §11.4](issue/013-tile-microarchitecture-basic-parameters.md#114-完整-4096³-split-k-gemm)。
