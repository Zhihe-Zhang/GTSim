# 寄存器表达式提取复用与完成状态扫描优化

日期：2026-12-02。接续 [寄存器链聚合](register-chain-aggregation.md)。
保留原动态 HBM、LLC-NoC、L2、KVD、TSM 竞争，不修改硬件参数或模拟粒度。

## 实现范围

1. `RegisterSamples` 在一次提取中复用纯寄存器表达式的访问几何和操作工作量。
   从实际表达式、buffer shape/strides/elem_offset/indices 收集变量；键包含这些变量的
   Address 值、完整执行域、线程/向量坐标、符号范围和局部分配大小。
   外层循环变量若不影响该表达式，不会使相同样本失效。每次仍重新建立当前 RAW/WAR/WAW、
   控制和同步依赖，不缓存数据值、节点完成时间或带宽分配。
2. 缓存只接受可证明的浮点寄存器访问及纯算术。整数数据缓冲、间接地址、谓词、别名、
   BoundValue/延迟绑定、外部存储访问以及未支持的表达式继续逐次解释。
   缓存最多 128 项，执行域键的权重不超过 65,536；返回操作字典的独立副本。
3. 相同 IR 索引引用的点式读写直接判等，不重复逐元素解释。
   不同表达式仍按原标量求值检查，跨索引依赖不会变成点式计算。
4. 语义窗口的退休检查记住每个 lane 当前迭代中连续完成的区域前缀。
   已完成状态在退休前不会回退，因此后续只从第一个未完成区域继续。
   乱序完成的后续区域、窗口推进及跨阶段重置保持原有行为；不改变候选区域遍历顺序。

本轮没有把循环直接降成一个计算节点：仍先建立依赖，再使用上一轮的链聚合证明。
复用提取样本与寄存器链折叠是两种独立优化；普通构图输出和完整事件轨迹应完全相等。

## 验证方法

- `tests/region_samples.py` 检查键变化、别名/绑定回退、容量上限、可变对象所有权，
  并对归档的掩码、绑定、间接索引、规约样例比较完整 DAG 和事件序列。
- `tests/region_model.py` 检查多 lane、乱序完成、窗口迭代和阶段切换的退休行为。
- mHC pre-gemm 单 CTA 对照同时保留链聚合，仅关闭样本缓存：DAG、结果字典及事件哈希完全一致。
- 完整 64 CTA 的扫描优化前后共 **573,039** 条事件，哈希完全相同；DAG、结果字典也完全一致。
  开关 trace 的结果字典相同。带 trace 的耗时不混入正常速度比较。

```sh
python tests/region_samples.py
python tests/region_model.py
python tests/benchmark_tile_speed.py --case mhc_pre_gemm --scope cta \
  --no-register-sample-cache --trace-hash --cache-library /path/to/gtsim_region_cache.so \
  --output reference.json
python tests/benchmark_tile_speed.py --case mhc_pre_gemm --scope cta \
  --trace-hash --cache-library /path/to/gtsim_region_cache.so --output cached.json
python tests/benchmark_tile_speed.py --case mhc_pre_gemm --scope full \
  --cache-library /path/to/gtsim_region_cache.so --output full.json
```

`--no-register-sample-cache` 仅供基准对照。完整本轮基线使用保存的优化前源码副本，
包括原退休扫描和索引判等；它与新版本均启用上一轮的寄存器链聚合。

## 完整算子实测

相同共享 aarch64 主机、Python 3.14.6、同一 native cache 库和 profile，顺序运行。
以下均关闭 trace/cProfile，完整执行 64 CTA；为单次测量，不是独占主机上的重复统计。

| 阶段 | 本轮优化前 | 本轮优化后 | 加速 |
|---|---:|---:|---:|
| IR 提取/构图 | 58.441 s | 14.511 s | 4.03× |
| Program 校验 | 1.166 s | 1.386 s | — |
| 仿真 | 46.958 s | 37.600 s | 1.25× |
| 总耗时 | 106.565 s | 53.498 s | 1.99× |

峰值 RSS 为 145,108,992 → 140,177,408 B，区域数均为 30,976，
预测周期均为 **123777.410011 cycles（95.213392 μs）**。
构图期间缓存命中 3,904 次、未命中 192 次，减少重复解释，没有减少模拟的工作量。
两版完整 DAG 哈希相同；结果仅配置文件的绝对路径不同，去除这一来源字段后完整字典相等，
profile 文件 SHA256 相同。原始路径和全部结果保留在机器可读记录中。

带轨迹的独立对照：单 CTA 构图 54.338 → 16.790 s；完整 64 CTA 的退休扫描优化前后
总耗时 81.349 → 66.005 s。后者包含 573,039 条 JSON 事件的哈希开销，不作为正常运行速度。

工作区完整 CTest **65/65** 通过（120.52 s）。提交前另外将暂存源码单独导出、Release 构建，
独立 CTest **64/64** 通过（252.42 s）；它不包含未提交的 native/warp 测试改动。
独立快照的树哈希和日志哈希一并记录。原始报告、源码/配置/输入哈希和验证结果见
[机器可读记录](register-sample-reuse-results.json)。

## 剩余热点

语义阶段的候选区域仍按原顺序扫描；本轮只减少退休检查中的重复工作。
下一步可针对未改变依赖状态的区域引入后继唤醒，但必须保持同一时刻的提交顺序，
包括零耗时操作在本次遍历中立即唤醒后继的情况。仅把语义窗口换成另一种就绪队列，
未验证这些顺序之前，不能视为等价优化。

构图仍创建逐元素环境和中间依赖，样本复用不会消除所有这类工作；直接循环摘要需要进一步证明
中间结果是否被观察、外部输入是否变化，以及逐步工作量取整是否保持。
