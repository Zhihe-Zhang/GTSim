# 同次编译的双层 IR fixtures

这些 `.json.gz` 文件由 `scripts/gtsim_tile_export.py` 从真实 TileLang PrimFunc 编译导出，
包含完整序列化 IR、来源标记/侧表、结构化布局和哈希。常规测试不依赖编译器或 SDK。

编译器：`t-head/tilelang-for-sail`，提交
`cd65f13dbffffef1d72fed6620c74886cb1ab877`，目标 `ppu_15`。
在 `/home/wch/work/ppu/issue13-dual-ir` 的用户目录中生成，没有修改公共目录或全局环境。
已有主机导出环境只执行 lowering，不生成 ELF，不运行实卡。

| 文件 | 输入/来源 | 验证重点 |
|---|---|---|
| gemm_aiu_on / gemm_aiu_off | 官方 `examples/ppu/gemm/ppu_example_gemm.py`，M/N/K=128/64/96，tile=64/64/32，2 stages，BF16，128 threads | 同一语义的不同实际搬运通路、流水首尾与双缓冲 |
| softmax8x1024 | ISSUE 13 阶段核查中的独立语义探针，8×1024 FP32、128 threads | dim=1 max/sum、exp2/div、512 B 实际 workspace 复用 |
| deferred_reduce | 同一阶段核查的独立语义探针，32×512、四次 32×128 更新 | PartialFragment、跨循环 reducer epoch |
| fp4_expert_up_m256 | 已归档 DeepSeek V4.1 `gemm_fp4_expert` 的 `fp4_gemm_kernel`，M/N/K=256/2304/5120、block_K=32 | FP4 解包/FP8 GEMM、完整 18×8 grid、10240 B 物理 TSM |
| pointwise | 本目录 `export_probe.py` | 512 元素的 add→exp2→mul 同索引流水 |
| recurrence | 本目录 `export_probe.py` | 共享存储中 16 元素的串行前缀递推，不错误合并为独立流 |
| fill_value | 本目录 `export_probe.py` | `fill(data, S[0]+1)`：读取 4 B、求值一次后广播 |
| seeded_reduce | 本目录 `export_probe.py` | 32×512 四轮归约；init 捕获 S[0]，每个输出仅合并一次 |
| fill_shared / fill_fragment | 本目录 `export_probe.py` | 前序生产初值、表达式填充、源缓冲覆盖；fragment 显式复制布局 |
| fill_loop | 本目录 `export_probe.py` | 16 轮参数化填充，每轮读取不同标量，保留缓冲复用 |

前五个探针的工厂与初始阶段快照来自 ISSUE 13 中记录的
`/home/wch/work/ppu/ir-stage-review-20261202/probe.py`。原始 FP4 来源及下载信息另见
`tests/cases/deepseek_v41/gemm_fp4_expert/provenance/`。实际 pass options、输入 shape、
kernel 和数据类型都保存在包内，可从语义 PrimFunc 的 buffer_map 直接核验；不依赖文件名判断算子。

首批七个最终 IR 去除 `gtsim.origin` 后，均与无标记编译产物结构等价。
五个初始化探针也由真实编译产生，存储在 `/home/wch/work/ppu/issue13-value-bundles`；
上层和最终 device 中的输入读取均由回归检查，不把人工修改 IR 当作正常编译覆盖。
本目录包含十二类探针工厂，可在已配置的编译环境运行：

```sh
python tests/data/tile_bundles/export_probe.py build/tile-bundles
```

可用 `--cases pointwise recurrence` 等选项选择子集；FP4 工厂直接读取仓库内已归档源码，
不依赖临时下载目录。这十二类导出入口均已在用户目录中验证成功。

来源 ID 是单次编译内的身份，不承诺在不同编译选项、编译器版本或不同编译调用之间相同。
测试不把旧 warp 时间或真机时间当作新微架构模型的周期真值。
