# 双层 IR adaptor 覆盖回归

本次扩展将已有算子接入 `semantic tile IR + 同次编译 device 物理补充` 路径。
算术仍按计算量/组件吞吐量，搬运按有效字节/实际通路带宽建模；不加入 warp scheduler。
旧 device IR 入口保留，双层包入口不会在失败时偷偷转成 device/warp 图。

## 通用语义扩展

- **逻辑域**：并行体中的顺序语句、嵌套串行循环、条件、绑定值及整数索引状态。
  线程常量分支按真实参与线程域解释；fragment 坐标仍是逻辑 tile 坐标。
- **搬运**：省略单例维度后的相同矩形、完整连续 reshape、HBM 边界补零与输出裁剪。
  补零只产生目标侧工作，不计入 HBM 读取；边界随 CTA 改变时使用有界缓存的模板族。
- **规约**：absmax/abssum、输入类型转换、clear=False 每个输出合并一次。
  多级通信按低层顺序串联；低层能证明只有 local 数组和已知算术时，不虚构通信阶段。
  原有 workspace 生命周期及未初始化读取检查保留。
- **异步搬运**：AIU 和 cp_async 的路由、commit/wait、循环首尾和在途组。
  无法证明跨参数化迭代的异步组状态时进行有界展开，不丢掉 wait 或缓冲复用依赖。
- **原子回写**：标量指针和整 tile atomic add；同地址的多个更新保留各自贡献及顺序。
- **多 kernel 包**：保留所有阶段的完整 origin 校验，然后按指定设备函数的 origin 集合选择语义 launch。
  中间全局数组通过逐 launch 的编译器读写角色签名关联，禁止按参数序号或名字猜测。
- **只读整数输入**：根据 buffer identity 传递 readonly 分类；Bind 参数重建导致低层身份信息不足时，使用语义 IR 的写入/指针逃逸证明。支持稀疏索引/变长序列；形状必须在编译时绑定。
- **数据相关控制**：条件 block、循环边界、tile 地址必须等待其实际值生产者，不能因已知输入数据就删除读取和依赖。
- **绑定与显式线程域复审**：逐逻辑元素绑定保留其存储位置，消费者读取全部对应来源；
  scalar atomic 与 store 共用参与域选择。真实编译的同址/不同址/重叠/单线程用例分别核对贡献与依赖。

小于流式分组大小的独立向量域保持整块聚合，避免将短向量循环拆成逐行节点。
这保留工作量和存储依赖，但与逐行完成的模型相比，可能让行级重叠更保守。

## 覆盖与验证口径

固定编译器为 `cd65f13dbffffef1d72fed6620c74886cb1ab877`，目标 `ppu_15`。
`tests/data/tile_bundles/coverage/cases.json` 记录每个真实工厂、参数、绑定方法及回归范围；
压缩包保存同次编译的完整 IR，日常测试不需要 SDK、TileLang 或实卡。

回归分开记录以下证据，不能相互替代：

1. 完整 launch 的所有模板变体通过几何、初始化、依赖与工作量校验。
2. DeepSeek V4.1 13 个既有输入执行完整 grid。
3. 官方较大用例默认执行一个 CTA 的完整循环，不截断 K、序列长度或循环次数；
   这验证适配与模拟器集成，不等于重新完成它们的全卡时间对照。
4. 边界搬运、累加规约、重复地址 atomic、数据相关地址/循环控制使用独立小探针，验证明确公式及依赖。

`mha_inference_ppu` 的 combine 原源码存在未初始化累加输出，保持拒绝；历史覆盖只包含其主核。
通用目录的 MHA inference 是独立来源，combine 使用初始化规约，必须分别验证两个子核。
官方 backward 的公开计时边界只含主核；不把 preprocess/forward/后处理加入该计时范围。
原本处于阻断状态的 block-sparse、Sink backward、routed MoE 等不自动升级为已支持。

## 2026-12-02 覆盖扩展基线

[机器可读结果](benchmarks/issue13-tile-bundle-coverage-results.json)共 **36/36** 项通过，
其中 32 个历史输入/子核、4 个独立语义探针。每项保留实际运行版本的源码哈希；
修复前失败项已由对应修复后的结果替换，不能把旧失败记录当作当前状态。

| 范围 | 数量 | 完整 launch 校验 | 仿真范围 |
|---|---:|---|---|
| DeepSeek V4.1：FP8/FP4 量化、GEMM、稀疏 attention、mHC | 13 | 通过 | 全 grid |
| 两种 split-K GEMM | 2 | 通过 | 一个 CTA，完整 K 循环 |
| 官方 mHC post、pre-GEMM、pre-fuse | 3 | 通过 | 一个 CTA，完整循环 |
| MHA BHSD/BSHD、GQA forward、Sink 两种窗口 | 5 | 通过 | 一个 CTA，完整循环 |
| GQA backward、varlen backward、MHA backward 两种布局 | 4 | 通过 | 一个 CTA，完整循环 |
| 两份 GQA decode、PPU MHA 主核、通用 MHA 两个子核 | 5 | 通过 | 每个子核一个 CTA，完整循环 |
| 边界复制、累加规约、重复 atomic、索引/循环控制探针 | 4 | 通过 | 全 grid |

原有全量 CTest **63/63** 通过；最终修改后重跑相关的 5 组 CTest **5/5** 通过，
包含旧 device/warp 覆盖、tile 前沿调度、16 项原 bundle 测试及 12 项覆盖/计量测试。
固定公式包括 300 个 FP32 元素只读写各 1200 B、128 次同地址 atomic 保留 512 B 更新量、
absmax 类型转换与累加各自计数，以及索引/循环控制读取 8 B 后搬运两个 128 元素 tile。

构图性能仍不是全部优化完成：GQA decode 的全 launch 模板校验及准备约需数分钟，
大型 mHC pre-GEMM 也仍有显著构图/验证成本。报告将构图校验耗时与模拟执行耗时分开，
本轮不能据此声称大算子已经达到理想仿真速度。

## 复现

```bash
python tests/region_bundle_coverage.py
python tests/replay_bundle_coverage.py --output coverage.json
python tests/replay_bundle_coverage.py --case gemm_splitk_vec --full-grid --output splitk-full.json
python tests/replay_bundle_coverage.py --validate-only --output geometry.json
```

可指定 `--cache-lib /path/to/gtsim_region_cache.so` 使用原生区间缓存。
报告记录源码哈希、profile 哈希、编译包哈希、全 launch 工作量、实际仿真范围和宿主机耗时。
全 grid 的官方大算子回归成本可能很高，不能把默认单 CTA 的时间当作完整模型预测时间。

在固定编译器环境重新导出：

```bash
python tests/data/tile_bundles/coverage/export_cases.py --output /home/wch/work/ppu/reexport
```

导出只执行 host lowering，不执行设备 kernel。部分官方示例导入需要 `einops`；
本次通过 `/home/wch/work/ppu/issue13-coverage/deps` 隔离安装，没有修改公共环境。

寄存器仍是估计值：device 数组字节之和可能漏掉标量 Bind 临时值，故以语义存储足迹作为最小一致性下界，并在报告中保留两个数值。这不是实测物理寄存器分配或活跃区间分析。

## 保留的限制

2026-12-02 的纯寄存器链聚合不增加新的算子映射，而是压缩已支持的串行局部计算。
其证明条件及 mHC 全 64 CTA 的 104.409 s 端到端实测见
[聚合验证记录](benchmarks/register-chain-aggregation.md)。保留原来的动态带宽模型。
随后通过复用寄存器提取样本、减少完成状态重复扫描，完整同条件耗时进一步由 106.565 s
降到 53.498 s；DAG 和事件轨迹保持一致，见 [提取复用记录](benchmarks/register-sample-reuse.md)。

任意未知 intrinsic、非一致 lowering、含糊的 buffer lineage、非仿射 shared swizzle 以及无法证明的
部分 reshape 不会给出静默估计。输入驱动的分支需要实际整数数据。循环专门化和长流水展开仍可能
产生较多模板，覆盖度不等于构图性能已经最优。预测精度仍须用实际 PPU 算子数据校验。
