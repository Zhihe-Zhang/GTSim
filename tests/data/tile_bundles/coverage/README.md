# 双层 IR 算子覆盖样本

本目录包含 45 份真实编译包：DeepSeek V4.1 的 13 个输入、18 个官方工厂输入，以及 14 个小型语义探针。
通用 MHA inference 有两个设备子核；PPU 专用版本仅把历史已通过的主核纳入成功清单，未初始化的 combine 保留负例测试。

- 编译器：`t-head/tilelang-for-sail` 的 `cd65f13dbffffef1d72fed6620c74886cb1ab877`，目标 `ppu_15`。
- `cases.json`：源码位置、工厂调用、静态绑定、子核选择和默认仿真范围。
- `inputs.json`：只读整数测试张量；数据来自对应历史用例，`indexed_loop` 使用独立探针输入。
- `probes.py`：边界复制/复合循环、混合精度 absmax 累加、同地址 atomic、数据相关地址/循环次数。
  ISSUE 13 复审另加入两份嵌套并行/绑定等价写法，以及显式线程与逻辑 Parallel 各四份 atomic 输入。
  后者分别覆盖同址、不同址、部分参与且地址重叠并循环两次、单线程。
- `export_cases.py`：在固定编译器环境中重新导出；只执行 lowering，不生成 ELF 或执行设备 kernel。

包包含 semantic、materialized、tile_lowered、device 四个阶段及完整的编译器 origin、布局、存储证据与哈希。
常规回归只读取压缩包，不导入 TileLang。

```bash
python tests/region_bundle_coverage.py
python tests/replay_bundle_coverage.py --output coverage.json
python tests/data/tile_bundles/coverage/export_cases.py --case indexed_loop --output /home/wch/work/ppu/reexport
```

详见 [覆盖范围和验证口径](../../../../docs/tile-bundle-coverage.md)。

`bound_parallel` 在实际 semantic IR 中保留三个 Bind（标量广播、逐元素读取、第二级表达式），
不是只在 Python 源码中出现变量。显式线程 atomic 的真实编译产物保留线程编号和参与分支。
编译器会内联显式线程 atomic 中的单次使用局部变量，因此额外的线程临时变量回归通过等价 IR
变换插入 Bind，并明确区分这一结构回归与上述真实编译证据。
