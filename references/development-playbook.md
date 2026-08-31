# Megakernel 开发闭环

这份文档用于架构设计、实现计划和代码审阅。它不假设特定模型或 GPU。凡是与架构有关的数字，都应从目标设备和真实 workload 获取。

## 1. 先定义问题，不要先融合

whole-model megakernel 常见目标是压低 batch-1 decode latency、减少 host launch gap、避免算子间 HBM 往返，或者把通信和计算放进同一调度域。它不天然快。大 kernel 也会引入新的成本：寄存器和 shared-memory 上限按整颗 kernel 计，动态 scheduler 消耗 SM，barrier 放大长尾，调试和 profile 更难。

开始前固定以下内容：

| 项目 | 必须记录的内容 |
|---|---|
| 目标 | p50/p99 latency、tok/s、能耗或成本，选一个主指标 |
| workload | batch、prompt/decode、sequence/KV 长度分布、并发、speculative decode 配置 |
| 模型 | 层数、hidden/head/intermediate size、MoE 或混合结构、LM head 是否纳入 |
| 数值 | BF16/FP16/FP8/INT8/INT4、累加精度、容差和 reference |
| 硬件 | GPU 型号、SM 数、compute capability、L2/HBM、cluster/TMA/TMEM 能力 |
| 软件 | driver、CUDA、编译器、依赖版本、时钟和功耗策略 |
| baseline | eager、CUDA Graph、TensorRT-LLM/vLLM 或拆分手写 kernel |

先测 baseline 的逐 kernel 时间线。要确认 launch gap 和中间 HBM 流量在目标 workload 中确实值得解决。若主要时间已经集中在一个高效 GEMM，整模型融合可能只会牺牲库 kernel 的效率。

## 2. 建立三个模型

### 2.1 逻辑 DAG

节点表示语义算子或 tile task，边表示真实数据依赖。边上写清：

- producer 和 consumer；
- tensor/tile 范围及布局；
- 可见性要求；
- 是否允许重算、双缓冲或乱序；
- fan-in、fan-out 和完成条件。

不要把程序顺序误写成数据依赖。先暴露可重叠的边，再决定是否利用。

### 2.2 执行 DAG

把逻辑节点降为 GPU 可调度单位：layer/op/tile、目标 SM 数、warp-role、资源需求、预计 bytes/FLOPs、前驱计数和输出事件。执行 DAG 是 trace 中 `task_id` 的来源。

task 太大时，负载不均和 barrier tail 难以隐藏；太小时，queue、atomic、event 和 instruction dispatch 成本占主导。至少测试一组相邻粒度，而不是根据直觉确定唯一 tile。

### 2.3 资源与生命周期模型

列出以下资源的峰值和活跃区间：

- registers/thread、warps/CTA、CTA/SM；
- static/dynamic shared memory、DSM、TMEM；
- TMA descriptors、mbarrier、pipeline stages；
- global scratch、KV/cache page、queue 和 completion event；
- L2 复用范围、权重和激活的 HBM 流量；
- scheduler、loader、compute、store、communication 各自占用的 SM/warp。

用 liveness 图检查 buffer 能否复用。复用前要证明旧 generation 已经没有 reader；空间不够时优先缩短生命周期或分 K/分 stage，不要直接降低同步强度。

## 3. 选择执行形态

### 静态 schedule

固定模型、batch、shape 和硬件时优先考虑。编译期已经知道执行路径，就没有必要让每个 token 重做复杂的 runtime 决策。静态 schedule 的代价是变体增多，需要明确 dispatch key 和 fallback。

适合：batch-1 decode、固定 checkpoint、部署硬件稳定、极低 latency。

### 动态 task runtime

当 batch、sequence、MoE routing、speculative 分支或多 GPU 通信存在运行时变化时使用。需要考虑 scheduler SM、分布式队列、work stealing、event fan-in/out 和公平性。

适合：动态形状、服务批处理、MoE、跨 GPU overlap。

### 混合 schedule

常用做法是层内静态、层间或请求间动态；也可以让稳定的 decode 主路径静态化，只把可变路由放入动态队列。不要强求整颗 kernel 只有一种调度范式。

选择时记录：为什么需要动态性、每个动态判断依赖什么数据、判断频率、最坏分支成本、可以前移到 host 或编译期的部分。

## 4. 设计角色和流水线

常见角色包括 scheduler/controller、loader、compute consumer、storer、communication。角色可以固定到 warp/warpgroup/CTA/SM，也可以随 task 改变。固定角色更容易建立稳定流水；动态角色利用率更高，但分支、状态切换和资源峰值更难控制。

为每种 task 画出时间关系：

```text
enqueue ─ dequeue ─ load issue ─ load ready ─ compute ─ store ─ publish
                         └──── next-stage prefetch ────┘
```

明确 double/triple buffer 的 slot、phase 和首次/末次使用。预取深度由内存延迟、计算窗口和 buffer 预算共同决定。更深不一定更好；它可能增加 shared memory、降低 residency，并把等待移动到 barrier。

## 5. 同步协议要写成状态机

每个同步点都写清参与者、状态、合法转移和内存序：

```text
FREE(g) -> WRITING(g) -> READY(g) -> READING(g) -> FREE(g+1)
```

需要回答：

- 谁创建 generation，谁发布 READY；
- 有多少 consumer，最后一个 consumer 如何回收；
- 计数器是否可能 ABA 或回绕；
- producer/consumer 是否跨 CTA、cluster、SM 或 GPU；
- barrier 失败时是死锁、读旧数据，还是覆盖仍在使用的 buffer；
- acquire/release、threadfence、barrier arrive/wait 分别保护哪段数据。

全局软件 barrier 的参与 CTA 数不得超过可同时驻留的上限。resource usage、MIG/MPS、cluster launch 和目标 GPU 都会改变这个上限。无法静态保证时，使用不要求全体同时驻留的任务依赖或分层同步。

## 6. 实现顺序

### 第一步：可拆分 reference

保留算子级实现和中间 tensor 检查。reference 可以慢，但输入布局和数值语义必须与 megakernel 一致。为每种 task 保留独立 harness，它以后就是 shadow kernel。

### 第二步：最短正确路径

先串行或静态执行一个 token/一个 layer 子集。建立 task ID、buffer generation 和最终输出校验。不要同时引入 work stealing、多 stage prefetch 和量化。

### 第三步：加入 trace 骨架

在动态 scheduler 和深流水出现之前就加入 trace。至少记录 kernel anchor、task ready/start/end、barrier arrive/release 和 buffer publish/reclaim。具体格式见 [trace-spec.md](trace-spec.md)。

### 第四步：逐层加入重叠

每次只增加一种并发关系，例如 load/compute double buffer、跨 op software pipeline 或 compute/communication overlap。每一步都重跑 reference、trace invariant 和性能 baseline。

### 第五步：扩大 workload

从单 token、固定 shape 扩大到真实 KV 长度分布和服务并发。观察 p99、queue growth、task fairness 和 buffer pressure。平均 latency 改善不能掩盖周期性长尾。

## 7. 性能预算

先做简单 roofline 和调度预算：

```text
task_compute_floor = FLOPs / attainable_compute
task_memory_floor  = bytes / attainable_bandwidth
task_floor         = max(task_compute_floor, task_memory_floor)
scheduler_tax      = scheduler_cycles / useful_worker_cycles
```

`attainable` 来自同架构、同精度、相近 shape 的实测，不直接使用规格峰值。再估算：

- launch/HBM round-trip 可以省多少；
- persistent residency 损失多少 occupancy；
- scheduler、queue、barrier 和 fence 增加多少；
- 库 kernel 换成自实现 task 后损失多少局部效率；
- overlap 的理论窗口和实际 critical path。

如果理论可省时间低于测量噪声或实现税，停止整模型融合，改做局部 fusion。

## 8. 设计评审清单

- task graph 是否能还原真实依赖，没有把程序顺序当成必要依赖？
- 每个 task 的粒度和目标 SM 数是否有测量依据？
- 每类资源峰值是否按整颗 kernel 计算？是否检查 ptxas 报告和 occupancy？
- scheduler 与 worker 是否会争抢同一 pipe、cache line 或 atomic？
- queue 是否有背压、容量证明和 overflow 行为？
- barrier 是否可能等待未驻留 CTA？
- buffer owner、generation、publish 和 reclaim 是否闭合？
- 固定 workload 中的运行时分支能否前移到编译期？
- 动态 workload 是否有静态 fast path 和通用 fallback？
- trace 能否区分 ready、queue wait、execution、publish 和 barrier wait？
- 每类 task 是否可独立运行和 profile？
- 验收是否同时覆盖正确性、trace-off 性能和 p99？

## 9. 变更记录模板

```text
Hypothesis:
Evidence before change:
Affected task / role / stage:
Changed variable:
Correctness oracle:
Expected trace change:
Expected hardware-counter change:
Measured result:
Confounders / rejected alternatives:
Decision: keep / revert / follow-up
```

如果不能写出“预期 trace 会怎样变化”，说明假设还不够具体。
