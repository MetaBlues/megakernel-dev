# Megakernel 资源地图与阅读路线

这份地图不按“论文、代码、博客”分类，而按开发问题排序。阅读外部资料时，区分三类陈述：

- 资料直接展示或测量的结果；
- 资料作者的解释；
- 对当前项目的推断。

第三类必须回到本地 workload、目标 GPU 和编译版本上验证。

## 1. 先理解为什么需要 megakernel

### Look Ma, No Bubbles!

- 入口：[Look Ma, No Bubbles!](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- 重点：batch-1 LLM 推理中的 kernel launch gap、短 kernel 尾部、跨算子流水空洞，以及常规逐算子执行难以提前预取下一阶段数据的问题。
- 用法：建立 baseline 时，把 launch、fill/drain、尾部和 materialization 分开计时；判断模型级融合的收益上限。
- 边界：文章中的收益来自特定模型、硬件和实现。它说明机会从哪里来，不保证把任意模型塞进一个 kernel 都更快。

建议先带着三个问题读：逐算子执行浪费了多少时间？哪些数据本可在上一阶段预取？哪些尾部工作可以被别的 task 覆盖？

## 2. 看一份手写 whole-model megakernel

### HazyResearch/Megakernels

- 仓库：[HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels)
- 内部计时：[util.cuh](https://github.com/HazyResearch/Megakernels/blob/main/include/util.cuh)
- 调度与角色：[megakernel.cuh](https://github.com/HazyResearch/Megakernels/blob/main/include/megakernel.cuh)
- 重点：controller、loader、launcher、storer、consumer 等 warp-role 如何在一个 persistent grid 中协作；模型阶段如何变成长期存活的执行角色；内部时间戳如何覆盖 first/last load、use、store 等边界。
- 用法：设计第一版角色划分和 trace tag 时参考。先复刻它对角色、事件和数据所有权的组织方式，再按自己的 DAG 调整。
- 边界：`clock64()` 适合测同一 SM/同一 writer 上的相对间隔，不应默认所有 SM 的 clock 值可直接组成全局时间线。跨 SM 分析要做锚点校准或使用受支持的全局时间源。

阅读代码时重点追踪：谁创建 task、谁发布 ready、哪个角色第一次消费数据、谁负责最终 store、buffer 在哪个事件后才能复用。

## 3. 学 tile primitive 与异步流水

### ThunderKittens

- 仓库：[HazyResearch/ThunderKittens](https://github.com/HazyResearch/ThunderKittens)
- 论文：[ThunderKittens: Simple, Fast, and Adorable AI Kernels](https://arxiv.org/abs/2410.20399)
- 实践文章：[ThunderKittens 2.0](https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2)
- 重点：warp、warpgroup、block、grid 层级的 tile primitive；异步 copy；多阶段 pipeline；生产者/消费者分工；fence、barrier 和 tensor-memory 缓冲对流水空洞的影响。
- 用法：实现 task 内部的 load/compute/store pipeline，或检查某次“增加预取”为什么没有形成重叠。
- 边界：primitive、指令和最优 tile 往往依赖 GPU 代际。不要把某一架构的 warpgroup、tensor-memory 或 fence 方案原样外推到另一架构。

读 TK 时，不只抄 tile API。把每个异步阶段写成显式状态：buffer 由谁拥有、何时写完、何时可读、何时回收。

## 4. 跟一遍从普通 kernel 到 megakernel 的工程路径

### Grokking Megakernels

- 仓库：[Infatoshi/grokking-megakernels](https://github.com/Infatoshi/grokking-megakernels)
- 重点：从独立算子、融合和 persistent execution 逐步走到 Qwen3-0.6B megakernel；适合对照代码理解每一步减少了什么开销、又引入了什么同步和资源问题。
- 用法：作为第一个可运行版本的学习路径。每前进一步都保留前一版本作 correctness 和 latency baseline。
- 边界：教程路径强调可理解性。移到真实部署前，要重新检查量化语义、shape 覆盖、KV cache、错误处理、资源上限和目标 GPU 的代码生成。

## 5. 学编译器生成的 persistent task graph

### Mirage Persistent Kernel / MPK

- 仓库：[mirage-project/mirage](https://github.com/mirage-project/mirage)
- 论文：[Mirage Persistent Kernel](https://arxiv.org/abs/2512.22219)
- 设备端 profiler：[profiler.h](https://github.com/mirage-project/mirage/blob/mpk/include/mirage/persistent_kernel/profiler.h)
- 重点：把模型计算降为 SM 级 task graph；在一个 kernel 内做跨算子软件流水和去中心化调度；用设备端 tag、时间戳和分片缓冲记录 task begin/end；仓库 profiling 输出可用于重建 task 时间线。
- 用法：当手写状态机开始被大量模型变体淹没时，参考其 IR、task lowering、调度元数据和 profiler 设计。`profiler.h` 尤其适合作为固定大小事件、指定 writer 和离线重建的起点。
- 边界：编译器能生成调度，不会自动证明任意全局同步、资源生命周期或动态分支都安全。生成代码仍要通过 trace 不变量、residency 证明和目标架构验证。

## 6. 跟踪不同路线和新工作

### Awesome MegaKernel

- 索引：[qhy991/Awesome-MegaKernel](https://github.com/qhy991/Awesome-MegaKernel)
- 覆盖：whole-model、MoE、多 GPU、AMD、DSL、编译器和相关基础设施。
- 用法：发现新论文和代码库，检查自己的方案是否遗漏某类路线。
- 边界：它是动态索引，不是证据本身。性能、硬件支持和开源状态应回到论文、官方文档和仓库核对。

### AutoMegaKernel

- 论文：[AutoMegaKernel](https://arxiv.org/abs/2606.09682)
- 代码：[RightNow-AI/AutoMegaKernel](https://github.com/RightNow-AI/AutoMegaKernel)
- 重点：自动生成 megakernel、静态安全检查，以及面向不同架构的 retarget；把生成、验证和性能搜索放进同一条流程。
- 用法：设计自动代码生成器或搜索空间时，参考其合法性约束、候选筛选和跨架构重新调优思路。
- 边界：自动生成结果仍受模型覆盖、精度、编译器和搜索预算限制。“通过静态检查”不等于“所有并发交错都已验证”，也不等于在新架构上保持性能。

### Ada-MK

- 论文：[Ada-MK](https://arxiv.org/abs/2605.11581)
- 重点：把动态调度的一部分搜索前移到编译期，处理 shared-memory 约束、运行时分支和部署形状下的调度选择。
- 用法：当 workload 形状稳定、设备固定，而运行时 scheduler 开销明显时，评估静态或混合调度。
- 边界：编译期计划依赖其假设的 shape、资源和数据相关性。遇到动态长度、MoE 路由或多租户干扰时，需要保留受控的动态路径。

### Fleet

- 论文：[Fleet](https://arxiv.org/abs/2604.15379)
- 重点：面向 AMD 多 die/chiplet GPU，按缓存与互连层级进行 task 放置和调度；说明“所有 SM 等价、共享统一缓存代价”的平面模型在多 die 设备上并不成立。
- 用法：设计 AMD、多 chiplet 或多层缓存亲和调度时，先把拓扑、数据位置和 task stealing 范围写进执行模型。
- 边界：其具体机制与 AMD 架构相关；迁移到 NVIDIA 或其他系统时，保留层级局部性的分析方法，不照搬实现细节。

## 7. 用官方工具建立硬件证据

### Nsight Compute Profiling Guide

- 文档：[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- 重点：SchedulerStats、PM Sampling、Warp Sampling、stall reason、replay、section/metric 的定义和限制。
- 用法：先用 PM Sampling 对齐语义 trace，确认可疑时间窗口；再用 warp/PC sampling 和 Source/SASS correlation 缩到代码路径。
- 边界：指标名和可用性随 GPU 与工具版本变化。full replay 会改变缓存和动态任务顺序，persistent kernel 尤其要核对 replay 一致性。

阅读顺序：先理解 active/eligible/issued 的关系，再看 stall reason；先理解采样和 replay 的误差，再解释数值。

### CUPTI

- 文档：[CUPTI Documentation](https://docs.nvidia.com/cupti/)
- 教程：[CUPTI Python Tutorials](https://docs.nvidia.com/cupti-python/tutorials/tutorials.html)
- 重点：PM Sampling、PC Sampling、SASS Metric、Range Profiling 和 activity record。
- 用法：把分析采集接入 CI、基准平台或自定义 trace 工具，自动保存同一 `run_id` 下的语义事件和硬件采样。
- 边界：CUPTI 接口、权限、指标集合和开销依赖驱动与架构。采集程序需要能力探测、版本记录和降级路径。

### Compute Sanitizer

- 文档：[Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
- 重点：memcheck、racecheck、initcheck、synccheck；shared-memory hazard、非法访问、未初始化访问和同步 API 使用错误。
- 用法：在小而确定的 workload 上检查 buffer 复用、异步 copy、barrier 和边界路径。
- 边界：`racecheck` 主要检查共享内存 hazard，不能证明全局内存上的自定义 ready/fence 协议正确。Sanitizer 改变时序，不提供性能证据。

### CUDA C++ Programming Guide

- 文档：[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)
- 重点：cooperative groups、内存模型、barrier/pipeline、异步 copy、occupancy、`clock64()` 和设备资源限制。
- 用法：所有自定义同步、常驻 CTA 和内存可见性设计都应回到该文档核对语义。
- 边界：示例展示 API 语义，不替代本 kernel 在给定寄存器、共享内存和 launch 配置下的 residency 证明。

## 8. 推荐阅读与落地顺序

1. **机会判断**：Look Ma, No Bubbles!；测出 launch gap、尾部和 materialization。
2. **手写结构**：HazyResearch/Megakernels；画出 controller/loader/consumer/storer 的所有权和事件。
3. **task 内流水**：ThunderKittens；实现 tile、异步 copy 和显式 stage 生命周期。
4. **工程跟练**：Grokking Megakernels；保留逐步 baseline 和 correctness oracle。
5. **任务图与 profiling**：Mirage MPK；建立 task ID、设备事件和离线时间线。
6. **方案选择**：Ada-MK、AutoMegaKernel、Fleet；判断静态/动态、自动生成和拓扑感知是否适用。
7. **硬件归因**：Nsight Compute → CUPTI 自动化 → PC/SASS → shadow kernel。
8. **正确性关口**：CUDA Programming Guide + Compute Sanitizer + 项目自身协议不变量。
9. **持续跟踪**：Awesome MegaKernel；新条目必须回到一手资料验证。

## 9. 把资料变成项目决策

每读完一项资料，只记录以下内容：

```markdown
### <资料或机制>
- 它解决的本地问题：
- 可复用的机制：
- 依赖的硬件/shape/调度假设：
- 需要新增的 trace 事件：
- 可以否定它的实验：
- 若采用，正确性与回滚方案：
```

这样能避免资源地图变成收藏夹，也能防止把论文中的局部结果直接当成本地结论。
