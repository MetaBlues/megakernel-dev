---
name: megakernel-dev
description: 设计、实现、调试和优化 GPU/LLM whole-model megakernel 或 persistent-kernel runtime。适用于模型级融合、SM task graph、设备端调度、warp-role 流水、内部 trace、PM/PC/SASS 归因和 shadow kernel 验证；不用于操作系统 monolithic kernel，也不替代普通单算子 CUDA 调优。
---

# Megakernel 开发指南

这里的 megakernel 指 model-as-one-kernel 或 whole-model megakernel：一个常驻 GPU 的 kernel 承担模型的大部分计算、调度和同步。项目若对 megakernel 有不同定义，先采用项目定义，并在分析记录中写清边界。

## 工作准则

始终以这个观测模型组织开发和证据：

> 以 `task × SM/warp-role × pipeline-stage × occurrence` 为内部观测单位；设备端事件说明发生了什么，PM Sampling 说明当时硬件在忙什么，PC/SASS 与 shadow kernel 说明具体哪条路径为什么慢。

不要把 megakernel 当成一个不可拆的 CUDA kernel。设计时保留 task identity、依赖关系、角色分工和可关闭的 trace；分析时先找时间线上的空洞和长尾，再查看聚合 counter。

任何性能结论都要带上 GPU、driver、CUDA、编译参数、模型、精度、batch、sequence/KV 长度、调度模式和测量口径。区分以下证据：

- `measured`：本地原始数据可复现。
- `source-reported`：来自论文、作者文章或仓库，尚未本地复现。
- `inferred`：由观测推断，仍需实验排除其他原因。
- `unsupported`：当前硬件、工具链或代码路径不支持。

## 进入任务后先做什么

先检查仓库说明、构建入口、目标 GPU 和已有 benchmark。然后写一张简短的工作负载卡：

```text
GPU / compute capability:
CUDA / driver / compiler flags:
model / precision / quantization:
batch / prompt length / decode position / KV layout:
latency or throughput target:
reference implementation:
current kernel boundary:
correctness tolerance:
```

缺少信息时从仓库和运行环境获取。只有当不同选择会改变架构、数据布局或验收标准，而且无法安全推断时，才询问用户。

## 按任务读取参考文档

- 规划新 megakernel、拆 task、选择调度器、设计内存和同步时，读 [references/development-playbook.md](references/development-playbook.md)。
- 添加或审阅设备端 trace 时，必须读 [references/trace-spec.md](references/trace-spec.md)。
- 已有 trace、Nsight/CUPTI 数据或性能回归需要归因时，读 [references/analysis-playbook.md](references/analysis-playbook.md)。
- 需要理解论文路线、查实现样例或核对工具语义时，读 [references/resource-map.md](references/resource-map.md)。只加载与当前问题有关的小节。

设计与实现同时发生时，先读 development playbook，再读 trace spec。性能分析不清楚 task 语义时，先回到 development playbook 补 DAG、角色和依赖，不要凭 profiler 名称猜。

## 计时和 trace 的分工

总时延与内部阶段不要混在一套数字里。外层用同一 stream 或 CUDA Graph 依赖链上的 CUDA Event 测量 wall time；graph instantiate/upload、warm-up、trace buffer 清零和 D2H 拷贝放在计时区间之外，除非目标本来就是端到端时延。独立重复多组样本，至少报告 median、p95 和 p99，最终性能以 trace-off build 为准。

内部观测分两种实现：

- 固定路径、每个 writer 只执行一次的单算子，可用 `[iteration][writer][phase_slot]` 稠密 timing row。它适合快速拆分 preload、load、MMA、publish、wait 和 top-k。
- 动态调度、循环执行、work stealing 或 task 会重复出现的 megakernel，使用带 `task_id`、实际 executor、stage、occurrence、flow 和本地 sequence 的语义事件流。固定 slot 会覆盖重复事件，不能承担这类分析。

稠密 timing row 的聚合必须保留原意。`max(end)-max(begin)` 只表示完成前沿推进量，不是任一 writer 的阶段耗时。阶段分析至少同时给出逐 writer duration、入口/出口 spread、stage envelope 和参与者数量，详见 trace spec。

为了分离入口偏斜，可以增加 barrier-normalized 诊断运行，但它会改变 overlap、缓存、竞争和调度。自然执行与 barrier-normalized 执行是两种实验，不能把后一种数字当作生产性能。

## 开发闭环

每轮只处理一个有证据支持的问题：

1. 固定 workload 和拆分 kernel/reference baseline。
2. 写出 task graph、buffer ownership、同步 phase 和资源预算。
3. 先实现最小正确路径，同时保留可独立运行的 task/shadow kernel。
4. 加入可完全关闭的设备端 trace，校验事件完整性和开销。
5. 通过语义时间线找 critical path、空闲区间、barrier skew 和长尾 worker。
6. 用 PM Sampling 检查同一时间窗口的 DRAM、L2、Tensor/SM pipeline 活跃度。
7. 用 PC/SASS 或 shadow kernel 区分算子本身、调度、同步和资源占用问题。
8. 只改一个主要变量，重跑正确性、trace-off 性能和目标 workload。

不要先运行重型全量 profile 再寻找问题。动态调度的 persistent kernel 会被多 pass replay、缓存恢复和 instrumentation 明显扰动；先用低开销时间线缩小范围。

## 不可破坏的约束

- 全局或 cooperative barrier 前，证明所有参与 CTA 能同时驻留。无法证明时，不使用依赖全 grid 常驻的 barrier。
- 每个 queue slot、scratch page、shared-memory stage 和输出 tile 必须有明确 owner、generation/phase 和回收条件。
- `ready` 只能在数据和同步语义真正可见之后发布；不要用性能实验弱化 acquire/release 或 barrier 语义。
- task ID 在同一份 trace 中稳定且唯一，能够还原 iteration、layer/op、tile 和 occurrence。
- trace-off 路径必须在编译期消除。仅用运行时 `if (profile)` 不能证明零开销。
- 时间戳只能代表写入者已经到达的语义边界。lane 0、warp、CTA 和 grid 的完成含义不能混用，也不要为了让时间戳整齐而新增同步。
- `%globaltimer` 读取中的 compiler clobber 不是 GPU memory fence。trace 不能替代算法的 acquire/release、barrier 或可见性协议。
- 性能改动不得降低 reference coverage。涉及近似、量化或归约次序变化时，单独声明数值语义。
- 先运行正确性和 sanitizer 的缩小 workload，再做性能采集；不要拿 sanitizer 下的时间判断快慢。

## 何时停止

达到当轮验收条件后停止扩张范围。有效的结束状态包括：

- 找到了可复现的瓶颈，并用内部事件、硬件时间序列和代码位置至少两类证据交叉验证。
- 改动在 trace-off 模式下改善目标指标，reference 与压力测试通过。
- 证据否定了原假设，留下新的最小实验，而不是顺手重写调度器。
- 当前工具或硬件无法观测关键量，明确写出缺口和最小下一步。

## 交付内容

开发或分析结果应包含：工作负载卡、task/依赖模型、测量方法、原始 artifact 路径、关键指标、证据等级、结论、被排除的假设、改动前后对比和剩余风险。涉及代码时，说明 trace build 与 release build 的差异。
