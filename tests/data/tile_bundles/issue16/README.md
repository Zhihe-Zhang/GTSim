# ISSUE 16 归约执行分组样本

`sinkhorn_t256.json.gz` 是提交 `ee1e9be` 中
`tuning/ppu17-expanded-20261203/inputs/sinkhorn_t256/bundle.json.gz` 的原样副本。
其余八份 bundle 由同目录 `export_probes.py` 实际导出，不是手写归约执行图。

编译器为 tilelang-for-sail，提交 `cd65f13dbffffef1d72fed6620c74886cb1ab877`，
目标 `ppu_15`。每份 bundle 内有四层 IR、编译器文件哈希和导出配置。
导出时关闭 warp specialization 和 TMA lowering；样本只隔离归约布局，不声称覆盖 SDK PASM。
Fragment 占位符协议依据该提交 `src/layout/layout.cc` 的
`InputPlaceholder(i)` 和 `ReplicationPlaceholder()`；XOR/TSM 阶段依据
`src/tl_templates/ppu/reduce.h` 的 `AllReduce` 模板。

| 文件 | 形状、方向、类型 | 验证目的 |
|---|---|---|
| rows_sum | 4×4，行 sum，FP32，64 线程 | 同 warp 多输出、跨 warp 重复副本 |
| cols_min | 4×4，列 min，FP32，64 线程 | stride=4 |
| rows_max_fp16 | 4×4，行 max，FP16，64 线程 | 半精度归约 |
| cols_sum_bf16 | 4×4，列 sum，BF16，64 线程 | 舍入与列输出映射 |
| full_warp | 4×32，行 sum，FP32，128 线程 | 不同 warp 的输出不能共享取整 |
| cross_warp | 2×128，行 min，FP32，128 线程 | TSM 交换、同步和 workspace |
| stride8 | 8×8，列 max，FP32，64 线程 | 更大非连续 subgroup |
| tail | 4×32 tile，从 4×29 输入读取，FP32 | 有效访存尾块与中性填充参与线程的区别 |

运行 `python tests/region_reduction_groups.py`。静态参与掩码测试会在内存中修改样本并重新封印，
属于解析器的合成边界测试，不能当作编译器实际生成该掩码的证据。
数值测试按原 XOR 树逐级执行、每级按 FP32/FP16/BF16 舍入，检查输出坐标与重复副本；
不是在 PPU 实机上执行完整 kernel。跨 warp 样本另检查 TSM 字节数、同步边界和依赖。
