# tuning_tile_1203 工具索引

以仓库根目录为工作目录，先阅读各脚本的参数解析及相邻 README。目录迁移后的真实入口位于 tuning_tile_1203。脚本中的旧 tuning 路径可能需要显式适配到输出目录。

| 类别 | 入口 | 使用条件与回执 |
|---|---|---|
| 基线冻结、分组扫描 | ppu15-1203/frozen.py、sweep.py、slide_sweep.py | 冻结 DSL、profile 和输入。forward/backward/decode/quant/bf16 对应独立工作负载，固定形状不能直接代替 batch_20261202 |
| 编译语义与布局 | ppu15-1203/audit_bundles.py、semantic_mha.py | 校验 bundle 阶段关联，分别处理 BHSD 与 BSHD。编译接受性须配合地址、依赖和工作量检查 |
| CTA 访问次序 | ppu15-1203/panel_four.py、load_order.py | 证明坐标双射、输出唯一写者、跨 CTA 依赖满足。比较完整 grid 的 HBM/LLC/L2 流量 |
| K 分块与流水 | ppu15-1203/bf16.py、bf16_pipeline.py、splitk.py | 保留 K 累加顺序，核对最后一个 K 块、双槽容量、预取完成和覆写依赖 |
| Attention 结构与数值 | ppu15-1203/attention_forward.py、backward.py、decode.py；check_forward.py、check_backward.py、check_decode.py | 核对掩码、在线 softmax、BF16 probability 舍入、LSE、combine 初始化及所有子核 |
| MoE 与量化 | ppu15-1203/moe.py、routing.py、quantized.py；check_moe.py | 使用实际路由、分组 scale、FP4/FP8 编码和舍入。stage 服务估计须保留完整边界 |
| 异步 staging | ppu15-async-stage/stage.py | 保留地址集合、依赖和缓冲生命周期。模型资源通路必须与实际候选表示一致 |
| 直接 fragment 搬运 | ppu15-direct-copy/direct_copy.py | 仅融合相邻且单消费者的拷贝。消除 staging 要核对片段布局和完整写回。物理 lane 放置若未验证，应保留条件结论 |
| 行打包 | ppu15-vector-pack/pack_rows.py | 检查同构运算链、读写无冲突和生产消费依赖。shuffle/reduction 还需证明每个原始子组映射，工作量相同不足以证明数值等价 |
| Head/列分块、预装载 | ppu15-vector-pack/head_tiles.py、column_tiles.py、preload.py、expert_panel.py | 使用本次真实索引、shape 和 scale。核对重复 gather、BF16 舍入、32-wide K 累加和额外 TSM 容量 |
| Gather 路由证明 | ppu15-gather-audit/verify.py | 按操作 ID、源地址、重复请求序号还原目标 score slot。测试乱序响应、拆分响应、mask 和输出元素 |
| 独立回放和发布 | ppu15-vector-pack/verify.py、publish_tiling.py；ppu15-1203/upstream_compare.py、report.py | 运行保存的显式 DSL，以真实计时重建报告。前后版本、模型和输入必须单独标明 |

这些工具中有面向旧版 13 行演示的固定构造器。复用其变换原理和核验逻辑时，以新算子的归档 case 和 bundle 为依据生成候选，再用同一模型重放。所有多子核耗时必须覆盖完整子核列表。
