# ISSUE 13 第 15 节修复与本轮速度验证

本轮修复并行逻辑域 Bind 的生产者映射、显式线程 atomic 的参与范围，并优化纯布局求值、
模板族的重复结构准备和运行时就绪检查。硬件参数、带宽分配、缓存策略及计算量/吞吐量公式不变。
正确性修复会改变受缺陷影响的预测；下述速度对照选择原先没有触发缺陷的算例，检查优化本身的等价性。

## 验证方法

- 优化前为 `f5a83eaac61a82009f6139a1ef5671e5f402b5e6` 的 `scripts/configs/fixtures` 隔离副本。
- 同一远程 aarch64 主机、Python 3.14.6、同一个 native interval-cache 库；本任务的前后基准顺序运行。
  服务器为共享环境，另有其他任务，结果是实测单次耗时，不是隔离主机的重复统计。
- 使用相同归档 bundle、整数输入及硬件参数。两个副本的配置原始哈希因 LF/CRLF 不同；
  解码后文本完全相同，规范化文本 SHA256 为
  `8f6c4a4d342d208ea4fb2b1c15e4222e464e1e2f5575e01d3679826e9ec3718b`。
- 使用 `tests/benchmark_tile_speed.py` 分开测量提取、Program 校验、仿真，记录 CPU 时间和 RSS。
  速度结果不包含 cProfile；带完整流水哈希的运行包含相同的流水序列化开销。
- 图哈希覆盖可执行区域描述；完整流水哈希包含全部有序事件及逐组件带宽服务。
  预测结果比较仅排除报告中的 profile 路径及上述原始文件哈希，其余字段逐项比较。
- `full` 直接走正常全 grid 编译/仿真入口；`cta` 指一个 CTA 的完整循环。
  不先重复建立一个全 grid，再将其构建耗时算到单 CTA；不使用单 CTA 时间外推全卡时间。

## 已完成的基础验证

- 最终完整 CTest：**63/63** 通过，179.14 s。
- 双层 bundle 测试 **18 项**、覆盖测试 **16 项**；新增 10 份真实编译输入。
- 就绪前沿测试 **12 项**，包括与全扫描路径的完整流水比较、跨 lane/迭代距离、乱序完成、
  AIU 开关、相同时间闭包和多 CTA 竞争。
- 1000 个区域的链式依赖测试中，每次完成后只调用一次直接后继的可用域检查，
  不再扫描 1000 个区域。该操作计数是机制验证，不能替代完整算子的墙钟提速。
- 纯布局 AST 求值与原仿射解释路径输出的完整区域描述相等；模板族共享准备结果不修改输入，
  不泄漏寄存器分配、值状态及专门化证据。

## 性能与一致性结果

已完成的四组对照：

| 输入与范围 | 优化前总耗时 | 优化后总耗时 | 结果 |
|---|---:|---:|---|
| sparse_window，完整 1 CTA 算子 | 49.658 s | 42.118 s | 1.18× |
| FP4 expert GEMM，完整 18 CTA 算子 | 46.782 s | 41.406 s | 1.13× |
| GQA decode，完整单 CTA，17224 个 region | 263.834 s | 268.209 s | 未提速，约慢 1.7% |
| 4096³ split-K GEMM，完整 4096 CTA | 635.042 s | 640.059 s | 未提速，约慢 0.8% |

四组的可执行图与归一化后的预测结果逐项相等；前三组完整有序流水哈希也相等，
4096³ GEMM 未开启 trace，不声称验证了它的完整流水哈希。
后者包括总周期、工作量、缓存命中与搬运统计、物理组件服务量、事件数和峰值活跃状态。
GQA 对照含 411217 条流水事件，其提取约 150 s、校验约 17 s、仿真约 95–101 s。
该算例仍受已展开单次大 phase 的阻塞区域扫描与逻辑元素分析影响；
本轮针对参数化循环前沿的优化不能消除这个瓶颈，不能声称覆盖所有大算子或数量级提速。

完整 4096³ GEMM 的纯仿真耗时为 625.299 → 630.194 s；本轮没有解决大矩阵的运行时瓶颈。
原始数据和逐项检查见 [机器可读记录](issue13-review-speed-results.json)。

## 复现

```bash
python tests/benchmark_tile_speed.py \
  --repo /home/wch/work/ppu/issue13-speed-before \
  --case sparse_window --scope full --trace-hash \
  --cache-library /home/wch/work/ppu/tile-comparison-20261202-d514268/gtsim_region_cache.so \
  --output sparse-before.json

python tests/benchmark_tile_speed.py \
  --case sparse_window --scope full --trace-hash \
  --cache-library /home/wch/work/ppu/tile-comparison-20261202-d514268/gtsim_region_cache.so \
  --output sparse-after.json
```

GQA 使用 `--case gqa_decode --scope cta --trace-hash`；大矩阵使用
`--case gemm_splitk --scope full`，不加 trace，以测量完整预测路径。
没有调用 PPU SDK、生成 ELF 或运行实卡；这些结果不表示硬件预测误差已校准。
