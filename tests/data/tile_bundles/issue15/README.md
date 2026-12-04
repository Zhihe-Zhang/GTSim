# ISSUE 15：条件生产者与执行域的真实编译包

14 个包均由固定 TileLang 编译器 `cd65f13dbffffef1d72fed6620c74886cb1ab877`
针对 `ppu_15` 实际 lowering 导出，包含四阶段 IR、origin、存储布局和摘要。
未改写导出后的 IR，未生成 ELF，也没有执行设备内核。

源码位于 `../coverage/probes.py`；`cases.json` 记录工厂参数与 adaptor 的预期行为。

| 用例 | 验证内容 | 预期 |
|---|---|---|
| thread_bound / thread_inline | 逐线程数据条件下的常量写入 | 接受并保留条件依赖 |
| thread_compute / thread_atomic | 嵌套数据条件、部分线程参与、计算/atomic | 接受并保留两层条件依赖 |
| thread_static | 仅线程编号决定的参与域 | 接受，不增加条件计算或访存 |
| explicit_bind / explicit_inline | 显式线程映射下的多级 Bind / 内联表达式 | 接受，工作量与来源范围一致 |
| logical_condition_bind / logical_condition_inline | 嵌套逻辑 Parallel 中的数据条件 | 接受，不乘物理线程数 |
| mixed_bind / mixed_inline | 逻辑元素地址混入未映射的线程编号 | 一致拒绝 |
| mixed_condition_bind / mixed_condition_inline | 条件输入混入未映射的线程编号 | 一致拒绝 |
| mixed_atomic | atomic 操作数混入未映射的线程编号 | 明确拒绝 |

真实 semantic IR 中，thread_bound 保留 1 个 Bind（thread_inline 为 0）；
explicit_bind 和 mixed_bind 各保留 3 个 Bind（对应 inline 为 1）。
这些结构由测试检查，不能仅凭 Python 源码中的临时变量推断。

显式 Bind 和内联写法的计算量、搬运字节和实际数据来源相同，但区域划分不同；
独立 load 能否提前开始可能不同，不能将完整预测周期强制要求相同。

在已配置的固定编译环境中复现：

```sh
python tests/data/tile_bundles/coverage/export_cases.py \
  --manifest tests/data/tile_bundles/issue15/cases.json --output /path/to/exports
```

将每份 JSON 以 `gzip.compress(data, mtime=0)` 保存为同名 `.json.gz`。
常规回归 `python tests/region_domains.py` 不需要编译器或 PPU。
