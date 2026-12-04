# 纯寄存器累加链聚合验证（2026-12-02）

本轮保留原有动态 HBM、LLC/NoC、L2、KVD/TSM 带宽竞争，只减少局部计算链的调度节点。
静态带宽原型已按用户要求从当前工作区撤回，另存于 `E:/ppu/static-bandwidth-prototype/source.tar.gz`。
本记录的性能结果不混用该原型。

## 为什么已有 tile 聚合仍会产生很多节点

现有前端已把每条 pointwise 语句的并行元素合并为向量操作，并对可证明独立的块做 stream 聚合。
但 `TileExtractor.walk/parallel_body` 的串行循环仍逐次发出区域。mHC pre-GEMM 的每个 K tile
有 64 步 32×4 的平方和累加，64 个 K tile 共 4096 个小计算区域；每 CTA 全部共 4516 个区域。
“区域内部按工作量/算力估价”和“把连续串行区域合并”是两个不同的处理阶段。

## 本轮通用规则

`gtsim_region_aggregate.aggregate_register_chains` 在既有流水分析后处理完整区域描述：

1. 只考虑单次 phase 内连续的纯寄存器计算；排除存储流量、同步/control 边界及跨迭代窗口。
2. 各步操作 DAG 必须相同，目的视图相同；每步都是同一物理执行单元上的串行链，且没有 tail。
   多资源或分叉并行 DAG 保留，避免改变一个链在共享计算单元上的活跃 job 数和份额。
3. 后续步骤不能新增第一步未等待的外部输入依赖。所有跨区域 RAW/WAR/WAW 仍由原依赖分析给出。
4. 外部观察者在其依赖的最后一步形成切分边界。覆盖输入缓冲的 WAR fence 若依赖所有读者，
   可由链尾完成支配较早读者，不因这些冗余边重复阻止聚合；不同 lane/迭代语义保守保留切分。
5. 使用现有 `stream + recurrence=first_result` 表达重复串行服务。保留每一步原始元素数、dtype、
   grain/padding 和操作 DAG，通过 chunks 乘计量；不将 64 次小向量改成一次大向量后重新取整。
6. 合并全部实际输入视图并重接后继，保留分配容量。报告记录成员区域、origin 与删除的区域数。

这不是照搬 A6 对任意 VF 段取资源最大值的近似。本轮只折叠已经证明为连续单资源服务的链，
不改变计算量、计算峰值、原带宽调度或外部可观察的完成边界。浮点事件时间仍按原模拟器精度计算。

当前是构图后的压缩：仍会先提取各步，再合并，因而首先降低 Program 校验与运行时开销。
把同一证明提前到结构化循环提取阶段、减少逐逻辑元素访问分析，是后续独立工作。

## TileSim A6 参考范围

只读参考用户指定分支 `dev_zzh/a6_adaptation`，提交
`d2f0a232c47ae44a640a03a6400aa272ad169d4b`；配置名为 `A6_reference` / DV121。

- [A6 配置](https://github.com/Zhihe-Zhang/tilesim/blob/d2f0a232c47ae44a640a03a6400aa272ad169d4b/core/config/arc_config/A6_reference/A6_reference.yaml)
  使用 capped-per-core 通路模型，总带宽为 `min(N×单核上限, 共享上限)`。
- [VF 段成本](https://github.com/Zhihe-Zhang/tilesim/blob/d2f0a232c47ae44a640a03a6400aa272ad169d4b/core/backend/tile_op_costmodel/theo_vector/segment.py)
  递归乘循环次数，累计端口工作量，取最大端口周期；不模拟 VF 内部 membar 完成成本。
  A6 走这一路径，不调用逐指令 VFSim。
- [图调度器](https://github.com/Zhihe-Zhang/tilesim/blob/d2f0a232c47ae44a640a03a6400aa272ad169d4b/core/backend/evaluation/graph_scheduler.py)
  构造 predecessor 计数与 successor 表，用就绪堆推进事件。
- [COPY 服务日历](https://github.com/Zhihe-Zhang/tilesim/blob/d2f0a232c47ae44a640a03a6400aa272ad169d4b/core/backend/evaluation/copy_overlap.py)
  保留依赖，区分请求与 FIFO 服务时间。该分支默认开启 copy overlap；L2 默认请求 SDCM，
  不支持时按策略报告并关闭，不能将它一概描述为“完全不建模缓存”。A6 配置没有启用可选 shared_hbm。

没有对两套模拟器进行同输入/同硬件参数的速度对比，不据此声称 PPU 与 A6 的预测精度等价。

## 复现与验证范围

```sh
python tests/region_aggregate.py
python tests/benchmark_tile_speed.py --case mhc_pre_gemm --scope cta --unaggregated \
  --cache-library /path/to/gtsim_region_cache.so --output reference.json
python tests/benchmark_tile_speed.py --case mhc_pre_gemm --scope cta \
  --cache-library /path/to/gtsim_region_cache.so --output aggregated.json
python tests/benchmark_tile_speed.py --case mhc_pre_gemm --scope full \
  --cache-library /path/to/gtsim_region_cache.so --output full.json
```

`--unaggregated` 仅是基准工具的对照开关，不修改算子或硬件配置。
测试包括 grain 取整、独立消费者、新输入依赖、WAR 回收、存储/同步/跨 lane 边界、多资源/分叉 DAG，
以及 64 CTA 驻留竞争时的工作量和外部完成时刻对照。

## 最终实测结果

同一远程共享 aarch64 主机、Python 3.14.6、同一个 native cache 库，使用完全相同的最终源码、
归档输入和配置。进程顺序运行、关闭 trace/cProfile；以下为单次测量，不是独占机器的重复统计。

| mHC 范围/模式 | 区域数 | 提取 | 校验 | 纯仿真 | 总耗时 |
|---|---:|---:|---:|---:|---:|
| 单 CTA，不聚合 | 4516 | 53.644 s | 2.473 s | 89.005 s | 145.121 s |
| 单 CTA，聚合 | 484 | 54.420 s | 1.137 s | 0.765 s | 56.322 s |
| 完整 64 CTA，聚合 | 30976 | 56.770 s | 1.121 s | 46.518 s | 104.409 s |

单 CTA 纯仿真加速 **116.33×**，端到端加速 **2.58×**。两版均预测 **51906.168 cycles**，
计算工作量、逐组件服务量、寄存器预算及完整 memory_stats 字典完全相等。事件数由 13911 降至 1881；
中间计算事件按设计被删除，因此不声称整个原始 trace 哈希相等。

完整算子为 2048 tokens、hidden=16384、token_block=32、hidden_block=256；64 CTA 全部完成，
预测 **123777.410011 cycles / 95.213392 μs**，峰值 RSS **140853248 B（134.33 MiB）**。
完整工作量等于单 CTA 的 64 倍。没有在本轮重跑未聚合的小时级全算子，
因此不将单 CTA 的 116× 外推成完整算子的加速比，也没有实机精度校准结论。

最终完整 CTest **64/64** 通过（140.53 s）；6 项新聚合测试及既有双层 IR/覆盖测试均通过。
原始报告、源码/输入/配置哈希、工作量和周期对照及 CTest 日志哈希见
[机器可读记录](register-chain-aggregation-results.json)。

当前主要剩余成本是约 54–57 s 的提取过程；本轮已经验证后端聚合的收益，
后续可以把这套输入/输出边界证明移到结构化循环提取处，避免先生成再删除 4032 个区域。
