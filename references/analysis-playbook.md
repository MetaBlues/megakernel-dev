# 细粒度分析与性能归因手册

## 1. 分析目标

分析 megakernel 时，不要从“哪项计数器异常”开始。先回答三个层次的问题：

1. **语义层**：哪个 task、哪个执行角色、哪个流水阶段在等待或拖尾？
2. **硬件层**：这段时间 SM、Tensor Core、L2、DRAM 和 warp scheduler 在做什么？
3. **代码层**：等待落在哪条控制路径、哪组指令或哪种访存行为上？

对应的证据链是：

> 设备端事件定位“发生了什么” → PM Sampling 解释“当时硬件在忙什么” → PC/SASS 和 shadow kernel 确认“具体哪条路径为什么慢”。

任何结论都应写清现象、证据、解释、反证、改动和复测结果，不要把单一指标直接当成原因。

## 2. 建立可比较的测量合同

每轮实验固定以下条件，并把它们写进报告：

- 模型、batch、prompt/decode 长度、KV cache 状态、数据分布和随机种子；
- GPU 型号、SM 数量、时钟策略、功耗上限、温度区间和独占状态；
- 驱动、CUDA、编译器、编译参数、提交版本和数值精度；
- warm-up 次数、测量次数、统计口径，以及是否丢弃首轮；
- baseline、trace-off、trace-on 三组结果；
- 正确性标准，包括绝对/相对误差、top-k 一致性或逐层 checksum。

至少报告中位数和 p95；短时 decode 还应看 p99。只看一次运行，容易把冷启动、DVFS 或后台干扰误判为代码变化。

### 2.1 外层 wall time 的测法

CUDA Event 是总时延基准。start/stop event 与 measured launches 放在同一 stream 或 CUDA Graph 依赖链上：

```text
instantiate/upload graph
warm-up launches
start_event
measured_launches[0..num_iters)
stop_event
```

`elapsed(start, stop) / num_iters` 适合得到单次 launch 均值，但仍要重复独立样本并报告 median、p95、p99 和 max。graph instantiate/upload、warm-up、trace buffer 清零、D2H 拷贝和解析放在事件区间外。若研究的是包含这些步骤的端到端延迟，再另设一份测量合同，不要混用。

设备时间戳只负责解释内部阶段。先在 trace-off build 上得到 wall time，再测 trace-on 扰动；最终性能数字不从内部时间戳求和得到。

### 2.2 建议的实验文件命名

```text
<git-sha>/<gpu>/<workload>/<variant>/<timestamp>/
  run.json
  latency.csv
  trace.bin
  trace.json
  pm-sampling.*
  pc-sampling.*
  ncu-shadow.*
  correctness.json
```

`run.json` 保存测量合同。其他文件必须能追溯到同一个 `run_id`。

## 3. 分层采集，不要一次打开所有工具

### 3.1 第一层：设备端语义事件

按 `trace-spec.md` 记录 `task × SM/warp-role × pipeline-stage × occurrence`。这一层要低开销、可筛选、可重复，主要用于：

- 重建 task 生命周期和依赖发布；
- 识别 queue wait、barrier wait、resource wait、load/compute/store 时间；
- 划分 fill、steady-state、drain 和尾部阶段；
- 找到关键路径、拖尾 task 和负载不均；
- 为 PM/PC 采样提供时间窗口和语义锚点。

先验证 trace 自身的不变量，再用它做性能判断。出现未闭合 task、重复资源归还、生产者发布早于数据可见等现象时，应先按正确性问题处理。

### 3.2 第二层：PM Sampling

PM Sampling 以时间序列观察硬件活动，不依赖每个 kernel 单独结束，适合 persistent megakernel。优先采集一组小而稳定的指标：

- SM 活跃度与 issue 活动；
- Tensor Core、FP/INT 管线活动；
- DRAM 和 L2 吞吐、命中或扇区活动；
- 活跃、eligible、issued warp 的变化；
- 必要时再增加共享内存、原子或特定管线指标。

使用 kernel 入口/出口和显式 phase mark 对齐设备 trace 与 PM 时间轴。若两套时间戳不能直接换算，至少在同一运行中写入两个以上锚点，拟合线性映射，并检查漂移。

PM Sampling 回答的是“某段时间整体在忙什么”，通常不能直接说明是哪一个 task 导致。需要先用设备 trace 圈出时间窗口，再解释窗口内的硬件表现。

### 3.3 第三层：Warp/PC Sampling 与 SASS 归因

当某个 phase 或 role 已经定位后，再采集：

- warp stall sampling：观察被采样 warp 的阻塞类别；
- PC sampling：把样本归到程序计数器；
- source/SASS correlation：把热点 PC 映射到指令和源码；
- SASS metric：确认特定指令类别、内存空间或执行管线。

注意两个边界：

1. warp/PC sampling 是统计样本，不是完整时间线；
2. stall reason 只有在 issue slot 没有得到有效利用时才值得追究。某些 warp 在等待，并不代表整个 SM 因此停住。

因此，先看 issued/eligible 活动，再解释 stall 分布。不要看到 `long scoreboard` 就直接下结论说“内存慢”。它也可能来自低并行度、依赖链、地址分散、某个稀疏分支，或少量拖尾 warp。

### 3.4 第四层：shadow kernel

Nsight Compute 的完整 section 或多次 replay 可能改变 persistent kernel 的调度、缓存状态和队列行为。对于已定位的路径，把它抽成 shadow kernel，再做重型 profiling。

shadow kernel 必须尽量保留：

- 相同 tile、layout、数据类型、量化和累加语义；
- 相同核心循环、地址计算、异步 copy、barrier/fence 顺序；
- 接近的寄存器、共享内存和线程块配置；
- 可复现的输入分布及边界条件；
- 必要的上游状态，例如 KV 索引、稀疏路由或量化 scale。

同时记录它与原 megakernel 的差异：缺少竞争、跨 task 干扰、缓存热度、队列抖动或 CTA 常驻约束时，shadow kernel 只能解释局部代码效率，不能替代整 kernel 结论。

## 4. 一套可执行的分析顺序

### 步骤 A：先做正确性和 trace 自检

1. 在最小 workload 上运行 reference 和 megakernel。
2. 比较最终输出，并在二分定位时打开逐层 checksum。
3. 检查 trace 不变量、overflow、writer slice 边界和时间戳单调性。
4. 在缩小后的 workload 上运行 Compute Sanitizer。
5. 对比 trace-off 与 trace-on 的数值结果和 task 顺序。

若 trace-on 改变了死锁、队列顺序或结果，先修 instrumentation。不要把这种运行拿去做性能归因。

### 步骤 B：把总时延拆成阶段

用设备事件划分：

- kernel 启动与初始化；
- pipeline fill；
- steady-state；
- layer/epoch 切换；
- drain 与最终 store；
- kernel 退出。

每个阶段计算：

- task 数、吞吐、p50/p95/p99 service time；
- ready-to-dequeue、resource wait、barrier wait；
- 各 role 的 busy fraction；
- SM 间 task 数和工作时间的离散程度；
- 关键路径长度和非关键等待。

先解释总时延的最大组成项，再处理局部小热点。

若输入是 `[iteration][writer][phase_slot]` 稠密 timing row，不要先跨 writer 取 `max` 再把相邻边界相减。按以下口径分别输出：

- 同一 writer 的 `end-start`，报告 p50/p95/p99/max；
- 入口和出口的 `max-min`，分别表示 entry/exit spread；
- `max(end)-min(start)`，表示 stage envelope；
- `max(end)-max(start)`，仅命名为 completion-front advance；
- 每轮有效参与者、缺失 slot 和无效样本数。

两个 `max` 可能来自不同 writer。completion-front advance 不能代替阶段耗时，也不能与逐 writer duration 混在同一列比较。

### 步骤 C：找关键路径，不按总耗时排序

一个耗时很长的 task 未必影响 kernel 结束。应把事件重建为依赖图：

- task 内部阶段是顺序边；
- producer publish 到 consumer start 是依赖边；
- barrier generation、buffer ownership 和资源复用形成同步边；
- 同一执行资源上的串行工作形成资源边。

从 kernel end 反向求最长路径，标出每段的运行时间和等待时间。优化优先级按“缩短后能否缩短关键路径”排序。

### 步骤 D：把语义窗口与硬件时间线叠合

对每个可疑窗口提出可证伪假设。例如：

- “loader 等待来自 DRAM 饱和”；
- “consumer 空闲来自队列发布过晚”；
- “barrier 尾部来自某个 SM 的任务分配不均”；
- “计算阶段变长来自寄存器压力造成的占用率下降”。

再检查 PM Sampling 是否支持。若不支持，保留反证并换假设，不要筛选指标来迎合原判断。

### 步骤 E：缩到 PC/SASS

只有在 role、phase 和时间窗口已经明确后，才做 PC/SASS 归因：

1. 用过滤条件只保留相关 task、SM 或 warp-role；
2. 采样可疑窗口；
3. 把热点 PC 映射到 SASS 和源码；
4. 检查依赖链、load/store 宽度、地址合并、分支和同步指令；
5. 抽取 shadow kernel，复现局部瓶颈；
6. 用最小改动做 A/B，再回整 kernel 验证。

### 步骤 F：做反事实实验

常用的单变量实验包括：

- 固定 task 分配，关闭 work stealing；
- 把动态队列替换为静态表；
- 改变 pipeline depth，但保持 tile 不变；
- 暂时取消某类预取；
- 把全局原子换成每 SM 分片；
- 固定一个 role 的 warp 数；
- 禁用某种 task 融合，恢复中间 materialization；
- 对可疑 task 使用合成输入，隔离数据依赖分支。

需要分离 preload 与入口偏斜时，可以做一组 `PreloadSync=false/true` 对照。`false` 保留自然 overlap；`true` 在 preload 后增加 cooperative grid barrier，只用于 barrier-normalized 反事实。诊断版至少记录 `PRELOAD_READY`、`GRID_ARRIVE`、`GRID_RELEASE` 和 `COMPUTE_BEGIN`，并报告 arrival skew、逐 writer wait 和 release skew。

启用诊断 barrier 前重新做 occupancy/resource 计算，确认 cooperative launch 下所有参与 CTA 能同时驻留，并检查所有参与 thread 都会到达同一 generation。这个版本改变了缓存、竞争和调度，不能拿它的绝对时延替代生产路径，只比较它对假设的支持或否定。

每次只改一个主要变量，复测正确性、trace-off 时延、事件分布和相同 PM 指标。

## 5. 从症状追到可能原因

| 语义 trace 现象 | 同期硬件证据 | 优先检查 | 不要过早断言 |
|---|---|---|---|
| `READY → DEQUEUE` 很长，计算与内存管线都低 | SM 活跃但 issue 低，或整体空闲 | 依赖发布、队列轮询、任务发现、启动门槛 | 单纯增加计算 warp |
| 大量 dequeue probe/原子重试 | 原子或内存事务集中，scheduler role 很忙 | 全局队列争用、head/tail 伪共享、轮询退避 | “DRAM 带宽不足” |
| `LOAD_WAIT` 长，DRAM 接近可达带宽 | 多个 SM 同时受影响 | 实际字节量、布局、重用、压缩、prefetch 距离 | 只提高 occupancy |
| `LOAD_WAIT` 长，DRAM 吞吐不高 | eligible warp 少，memory dependency/scoreboard 样本集中 | MLP、地址合并、依赖链、稀疏访问、单通道热点 | “内存没跑满，所以不是内存问题” |
| L2 命中低且反复加载相同逻辑数据 | L2/DRAM 流量随 task 交错上升 | task 排序、tile 重用、缓存亲和、跨 SM 搬运 | 先改算术指令 |
| L2 命中高但等待仍长 | 内存吞吐低、相关 PC 集中 | 串行依赖、原子、sector 利用率、过少 outstanding request | “缓存命中高就没问题” |
| `COMPUTE` 长，Tensor Core 活跃度低 | eligible/issued 低或非 Tensor 指令占比高 | 指令依赖、地址/反量化开销、warp 分工、分支 | 默认归因于 Tensor Core 峰值不足 |
| Tensor Core 长时间高活跃 | 关键路径确实落在 compute | tile、数据类型、融合收益与计算量 | 继续堆预取必然有收益 |
| barrier 到达时间分散 | 少数 SM/task service time 明显偏长 | 静态分配、数据相关工作量、stealing、公平性 | barrier 实现本身慢 |
| barrier 到达整齐但 release 晚 | 同步 PC 集中、fence/atomic 活动异常 | generation、计数复位、内存序、leader 路径 | 负载不均 |
| `STORE/COMMIT → TASK_END` 拖尾 | store、membar 或 cache writeback 活动集中 | store 合并、发布 fence、最终 materialization | 只优化主 GEMM |
| loader 与 compute 几乎串行 | DRAM 与 Tensor 活动交替而不重叠 | stage ownership、prefetch 距离、wait 位置、buffer 数 | 盲目再加一层 buffer |
| 平均利用率好但 p99 差 | 周期性低谷与 drain/epoch 对齐 | 公平性、长尾 task、资源回收、阶段切换 | 只看整段平均值 |
| trace-on 后顺序或耗时分布明显变化 | trace 写流量或原子活动可见 | buffer 设计、采样率、writer 分片、编译消除 | 将 trace-on 结果当作真实基线 |

## 6. 正确解释常见指标

### 6.1 Active、Eligible 与 Issued Warp

- `active` 高：有较多驻留 warp，不代表它们能执行。
- `eligible` 低：很多 warp 被依赖、同步或资源条件挡住。
- `issued` 低：scheduler 没有持续发出指令，需要结合 eligible 和采样 stall 看。

分析顺序应是 issue slot 利用情况 → eligible 数量 → stall 样本 → 热点 PC。不要从 stall 百分比倒推整段时延。

### 6.2 Occupancy

occupancy 是隐藏延迟的手段，不是最终目标。persistent kernel 还会用固定 CTA、专用 warp 和大量共享内存换取跨算子复用。应同时观察：

- 实际驻留 CTA 是否满足全局同步假设；
- 寄存器/共享内存是否导致预期 CTA 无法常驻；
- eligible warp 是否真的随 occupancy 改善；
- 增加 occupancy 是否破坏 tile、缓存重用或流水深度。

### 6.3 吞吐与实际字节量

用算法实际需要搬运的字节计算 effective bandwidth，同时报告硬件计数器看到的 DRAM/L2 流量。两者差距可以暴露重复加载、sector 浪费、write amplification 或缓存重放。

### 6.4 寄存器、共享内存与 spill

每次改变模板参数、角色数或 pipeline depth 后，记录：

- registers/thread；
- static/dynamic shared memory/CTA；
- local load/store 或 spill；
- 理论和实际驻留 CTA；
- SASS 大小与是否出现异常的指令缓存压力。

资源变化会同时影响并发、同步安全和代码生成，不能只用最终时延概括。

## 7. 工具职责与使用边界

### Nsight Systems

用于看进程级时间线、kernel 生命周期、CPU/GPU 交互和粗粒度 GPU 指标。它能判断 launch gap、宿主端停顿和多 GPU 通信是否值得进入 megakernel 内部分析，但不能替代 task 事件。

### Nsight Compute

用于 PM Sampling、SchedulerStats、Warp/PC Sampling、SourceCounters、SASS 关联和资源报告。先用小 section set；完整 replay 留给 shadow kernel。动态调度的 persistent kernel 对 replay 很敏感，必须检查每轮 replay 是否仍执行同一任务序列。

### CUPTI

用于把 PM Sampling、PC Sampling、SASS Metric 或 range 采集接入自动化测试。生产化采集时要版本化指标名、设备能力和采样配置；不同架构上可用指标及含义可能不同。

### Compute Sanitizer

在缩小后的 deterministic workload 上分别运行：

```bash
compute-sanitizer --tool memcheck <program> <args>
compute-sanitizer --tool racecheck <program> <args>
compute-sanitizer --tool initcheck <program> <args>
compute-sanitizer --tool synccheck <program> <args>
```

`racecheck` 重点覆盖 shared-memory hazard，不代表全局内存发布协议已经正确。异步 copy、barrier、fence、越界和未初始化读取需要结合相应工具及协议不变量检查。Sanitizer 会显著改变时序，不用于性能数据。

## 8. Shadow kernel 验证清单

抽取前：

- 已经用设备 trace 确认具体 task、role、stage 和 occurrence；
- 已经用 PM Sampling 说明这段时间的硬件瓶颈候选；
- 保存该 task 的输入、索引、scale、边界和必要的前置状态。

抽取后：

- 结果与原路径逐元素或 checksum 一致；
- 核心 SASS 结构、寄存器和共享内存接近；
- 单次执行时间趋势与原路径一致；
- 对同一代码改动，shadow 与整 kernel 的方向一致；
- 报告明确写出无法复现的竞争、cache locality 和调度因素。

若 shadow kernel 很快而整 kernel 中同一路径很慢，优先回查资源争用、缓存干扰、调度等待和同步，而不是继续微调局部指令。

## 9. 实验矩阵

| 维度 | 最少覆盖 |
|---|---|
| correctness | 最小 shape、边界 shape、真实 shape、随机与极端输入 |
| workload | prefill/decode、短/长序列、典型 batch |
| schedule | 静态、动态或当前候选；至少一个反事实版本 |
| trace | off、低频、目标过滤、必要时完整 |
| pipeline | 当前深度及相邻一档 |
| placement | 角色数、CTA 数或 SM 映射的当前值及一个对照 |
| hardware | 目标架构；跨架构时分别校准，不直接外推 |

每轮只扩大一个维度。小 workload 先证明协议和 trace，真实 workload 再证明收益。

## 10. 结论模板

```markdown
## 结论
在 <workload/hardware> 下，<阶段或 task> 占关键路径 <比例/时长>。

## 证据
- 语义 trace：<事件与派生指标>
- PM Sampling：<同期硬件活动>
- PC/SASS：<热点路径或指令>
- shadow/A-B：<反事实结果>

## 排除项
- <被数据否定的替代解释>

## 改动
- <一个主要变量>

## 结果
- latency/throughput：<trace-off before/after>
- correctness：<标准与结果>
- 资源变化：<register/smem/occupancy/code size>
- 适用范围：<shape/architecture 限制>
```

只有当整 kernel 的 trace-off 结果在固定测量合同下改善，且正确性、同步安全和目标 workload 都通过，才把局部优化记为有效。
