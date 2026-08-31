# Megakernel 设备端 trace 规范

本规范解决一个具体问题：megakernel 只表现为一条很长的 GPU activity，怎样在不过度扰动执行的前提下，还原内部 task、角色、流水 stage 和同步关系。

## 两层计时合同

一份可解释的性能数据同时保留两层时间：

- CUDA Event 给出 kernel 或 graph 的 wall time，是 trace-off 性能结论的基准。
- 设备端时间戳给出语义边界，用来解释 wall time 花在了哪里。

推荐的 host 测量结构是：

```text
instantiate/upload graph
warm-up launches
start_event
measured_launches[0..num_iters)
stop_event

kernel_us = elapsed_us(start_event, stop_event) / num_iters
```

start/stop event 与 measured launches 必须位于同一依赖链。graph instantiate/upload、buffer 清零、trace D2H 拷贝和解析放在区间外；只有测端到端成本时才把它们纳入。重复独立样本并保存分布，不要只保留一次图回放的均值。

两层时间不要求逐纳秒相等。CUDA Event 包含所选依赖区间，设备时间戳只覆盖被记录的语义边界，而且 trace 本身有开销。两者应在误差和缺失区间允许的范围内大致闭合；若差距很大，先查遗漏阶段、计时区间和 instrumentation 扰动。

## 1. 观测坐标

每条事件必须能落到四个坐标上：

```text
logical task × physical executor × pipeline stage × occurrence
```

- logical task：iteration/token、layer、op、tile 或 communication chunk。
- physical executor：device、SM、CTA、worker、warp-role。通常不需要记录每个 thread。
- pipeline stage：queue、load、wait、compute、store、sync、publish。
- occurrence：同一 task 在循环、microbatch、speculation 或重试中的第几次执行。

如果 trace 不能同时回答“哪件事”“谁在做”“做到哪一步”“第几次”，后续很难建立因果关系。

## 2. ID 体系

### 2.1 `task_id`

`task_id` 在单次运行中必须唯一、稳定、可逆。推荐由 host/compiler 生成 task descriptor table，trace 只保存紧凑整数，离线再解析：

```text
task_id -> {iteration, layer, op_kind, tile_m, tile_n, tile_k,
            request/microbatch, occurrence, dependency_ids}
```

不要在 device 端写字符串。不要依赖指针作为 task ID；allocator、ASLR 和重编译都会破坏可比性。

固定 DAG 可以使用静态编号。动态 task 使用单调 occurrence 或 generation，并保留 descriptor snapshot。ID 回绕前必须停止记录或扩展 generation。

### 2.2 `writer_id`

`writer_id` 在一份 trace 中标识唯一的实际写入者。不要把可在不同 SM/CTA 上重复出现的 role 枚举直接当作 `writer_id`；固定分片按这个 ID 寻址，ID 碰撞会让多个 writer 并发覆盖同一 slice。

推荐由 host/compiler 为每个实际 writer 分配 `[0, writer_count)` 内的稠密 ID，并保存一一对应的离线映射：

```text
writer_id -> {device, executor_kind, executor_id,
              sm_id/cta_id, local_role_id}
```

需要用公式生成时，必须同时编码 executor 和 executor 内的 role：

```text
local_writer_id = executor_id × writers_per_executor + local_role_id
writer_id       = device_base[device] + local_writer_id
device_base[d]  = sum(writers_on_device[k]), k < d
```

这里要求 `executor_id` 在 device 内唯一，`local_role_id` 在 executor 内唯一，且 `writers_per_executor` 是不会造成区间重叠的上界。writer 数量或角色布局不规则时，使用 host 分配的稠密 ID，不要勉强套公式。

离线映射表必须覆盖全部 `[0, writer_count)`，而且同一 ID 只能对应一个实际 writer。任务可能迁移或发生 work stealing 时，事件仍要携带执行当时的 `sm_id` 或 executor metadata，不能只依赖 writer 的静态映射。

### 2.3 `flow_id`

跨 worker 依赖、TMA completion、collective chunk 或 producer/consumer 关系使用 `flow_id`。它应把 publish 和 consume/ready 连接起来。不要用时间相邻推断依赖。

## 3. 事件词表

先建立小而稳定的核心词表，再按问题增加诊断事件。相同语义不要因为不同算子而创建不同名称。

### 3.1 kernel 锚点

| 事件 | 发出时机 | 用途 |
|---|---|---|
| `KERNEL_ENTER` | writer 完成基本初始化后 | 内部时间线起点 |
| `TRACE_ARMED` | trace buffer 和 filter 可用 | 区分初始化开销 |
| `ITER_BEGIN/END` | token/iteration 边界 | 周期和跨迭代比较 |
| `KERNEL_EXIT` | 最终同步之后 | 完整区间和 buffer 校验 |

### 3.2 scheduler 与队列

| 事件 | 发出时机 | 建议 payload |
|---|---|---|
| `TASK_READY` | 最后一个前驱满足，task 已可运行 | remaining deps=0、flow_id |
| `ENQUEUE` | task 对目标 queue 可见 | queue id、depth |
| `DEQUEUE_BEGIN/END` | 开始/结束领取任务 | queue id、probe/retry 次数 |
| `STEAL_BEGIN/END` | work stealing 区间 | victim、成功/失败 |
| `BACKOFF_BEGIN/END` | scheduler 主动等待 | 原因、循环次数 |
| `QUEUE_DEPTH` | 低频采样或状态改变 | queue id、depth |
| `TASK_ASSIGNED` | task 已绑定 executor | worker/SM、策略 |

`TASK_READY` 与 `ENQUEUE` 不是同一件事。前者说明依赖满足，后者说明调度数据结构已经发布；两者之间过长通常是 completion propagation 或 scheduler 路径的问题。

### 3.3 task 生命周期

| 事件 | 语义 |
|---|---|
| `TASK_START` | executor 开始处理 task，不含排队 |
| `TASK_END` | 该 executor 的主要计算结束 |
| `OUTPUT_PUBLISH` | 输出和 completion 对 consumer 可见 |
| `TASK_RETIRE` | descriptor、page 或 queue slot 已回收 |
| `TASK_CANCEL` | speculation、错误或条件分支取消 |

`TASK_END`、`OUTPUT_PUBLISH` 和 `TASK_RETIRE` 必须分开。大量 fence、fan-in 或 reference counting 会让计算结束后的尾巴很长。

### 3.4 pipeline stage

```text
LOAD_ISSUE
LOAD_WAIT_BEGIN / LOAD_READY
COMPUTE_BEGIN / COMPUTE_END
EPILOGUE_BEGIN / EPILOGUE_END
STORE_BEGIN / STORE_END
```

异步 copy 或 TMA 还应记录 slot、phase/generation、transaction bytes 和 completion object。为了找启动和排空气泡，可加入：

```text
FIRST_LOAD / LAST_LOAD
FIRST_USE  / LAST_USE
FIRST_STORE / LAST_STORE
```

这些事件在常态 trace 中不必全部打开。它们适合分析 stage overlap 和 pipeline fill/drain。

### 3.5 同步与内存生命周期

| 事件 | 语义 | 建议 payload |
|---|---|---|
| `BARRIER_ARRIVE` | 当前参与者完成 barrier 前工作 | barrier id、phase |
| `BARRIER_WAIT_BEGIN` | 开始阻塞等待 | barrier id、expected |
| `BARRIER_RELEASE` | wait 返回，可以继续执行 | phase、observed count |
| `BUFFER_ACQUIRE` | 获得 page/stage/slot | resource id、generation |
| `BUFFER_PUBLISH` | 内容对 reader 可见 | resource id、generation |
| `BUFFER_RECLAIM` | 最后 reader 完成 | resource id、generation |
| `FENCE_BEGIN/END` | 仅在调查 fence 开销时记录 | scope、semantic |

barrier 必须记录 arrive 和 release，不能只记一个时间点。`max(arrive)-min(arrive)` 描述上游 straggler，`release-arrive` 描述每个参与者实际等待。

### 3.6 通信

多 GPU/多 die megakernel 可以增加：

```text
COMM_POST
COMM_WAIT_BEGIN / COMM_READY
REMOTE_PUBLISH
REDUCE_BEGIN / REDUCE_END
```

payload 包含 peer、channel、chunk、bytes、generation。不同 GPU 的原始时钟不能默认同步，见第 6 节。

## 4. 记录格式

### 4.1 稠密 timing row

对于固定路径、每个 writer 每轮只经过一次每个阶段的 kernel，可以直接分配：

```text
timestamps[iteration][writer][phase_slot]
```

常见的 `phase_slot` 是 `START`、`PRELOAD_READY`、`LOAD_DONE`、`MMA_DONE`、`PUBLISH`、`WAIT_DONE` 和 `TOPK_DONE`。枚举值、离线名称表和 `kNumTimingSlots` 必须来自同一个定义，避免解析错位。

这种布局不做全局原子，定位问题很快，但适用范围很窄：

- 同一 writer、同一 slot、同一 iteration 只能写一次；
- 所有有效 writer 必须有明确的参与者集合；
- 动态 task、循环 stage、重试和 work stealing 不得复用同一 slot；
- 缺席者要靠 validity bitmap、generation 或每轮清零后的零值表示，解析器必须报告有效数量。

host 端用模板实例化关闭计时：

```cpp
if (timestamps == nullptr) {
  launch_kernel<false>(nullptr);
} else {
  launch_kernel<true>(timestamps + iter * writer_count * kNumTimingSlots);
}
```

这是 level 1 的阶段探针，不是通用 megakernel 事件格式。只要一个 task 或 stage 可能重复出现，就改用语义事件记录。

### 4.2 语义事件记录

基础记录优先保持 16 字节并自然对齐：

```cpp
struct TraceRecord {
  uint64_t timestamp;
  uint32_t task_id;
  uint32_t meta;
};
```

`meta` 可以打包：event、role、sm_id、flags。需要 queue depth、barrier phase、bytes 或 flow_id 时有三种办法：

1. 使用另一个 32/64 位 payload，记录变成 24/32 字节；
2. 把低频状态写入独立 side table，主事件保存索引；
3. 为特定事件解释 `task_id/meta` 的部分位。

优先选择容易离线验证的布局。为了少写几个字节而制造多种模糊解释，通常不划算。

每份 trace header 至少保存：

```text
schema_version
device UUID / compute capability / SM count
timer kind and conversion metadata
build id / git revision / compiler flags
workload id
writer count and capacity
filter and sampling policy
dropped/overflow count
task descriptor table version
```

schema 变化时升级版本，不要让解析器猜。

## 5. 写入路径

### 5.1 固定分片

为每个 writer 分配固定 slice：

```text
base = writer_id * capacity_per_writer
slot = local_sequence++
buffer[base + slot] = record
```

这样不需要每条事件做 global atomic。若多个 warp 写同一 slice，给它们独立子分片；只有无法固定 writer 时才考虑 block-local atomic 或全局 reservation。

### 5.2 写入者

- warp 级事件由 lane 0 写。
- CTA 级事件由固定 warp/lane 写。
- SM 级 scheduler 事件由唯一 scheduler writer 写。
- thread 级问题只在定向诊断中采样少数 thread。

事件语义必须与写入者一致。若 lane 0 比其他 lane 早到达，不能用它的时间戳代表“整个 warp 完成”，除非前面已有正确的 warp 同步。

`threadIdx.x == 0` 写入只证明该 thread 到达了埋点。埋点若紧跟算法本来就有的 `__syncthreads()`，才能把它解释为 CTA 已越过该 barrier；没有对应同步时，不得命名为 `CTA_*_DONE`。同理，warp-role 的阶段边界由该 role 的固定 lane 写，不能由无关的 CTA leader 代写。不要为了得到整齐的 trace 新增 `__syncthreads()` 或 `grid.sync()`。

### 5.3 容量和 overflow

开发期可用线性 buffer，容量用尽后停止写并增加 dropped count。ring buffer 只在必须持续观测时使用；它需要 generation/sequence，避免 host 把新旧记录拼在一起。

不要静默覆盖。解析报告必须显示每个 writer 的 event count、capacity、dropped 和最后 sequence。

### 5.4 不把 trace 当同步机制

trace buffer 是旁路观测，不能参与算法正确性。`volatile`、inline asm 或 compiler barrier 只能处理编译器行为，不能替代 CUDA memory ordering。也不要为“让 trace 看起来有序”随手增加 `threadfence`；这会改变被测对象。

若 host 在 kernel 结束后读取 trace，通常不需要每条记录做系统级 fence。若 host 或另一个 device 要在 kernel 运行期间消费 ring buffer，则单独设计 producer/consumer 协议、commit sequence 和 acquire/release，并测量其扰动。

## 6. 时间戳和对齐

### `clock64()`

适合同一 SM/writer 内的相对耗时。它是 per-SM 时钟，差值还可能包含 warp 被换出或未调度的时间，不能当作单条指令 latency，也不能直接对不同 SM 排序。

### `%globaltimer`

目标架构和工具链支持时，可用于 GPU 内跨 SM 的共同时间轴。PTX 将它描述为全局 64 位纳秒计时器，但它是 target-specific 的特殊寄存器，语义和精度仍以目标 GPU、driver 和工具链的实测为准。保存原始值、timer kind 和转换元数据，不要把它当作 SM cycle。

```cpp
__device__ __forceinline__ uint64_t read_global_timer_raw() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}
```

这里的 `"memory"` clobber 只限制编译器重排，不建立 CUDA 内存可见性，也不等于 `membar`、`threadfence` 或 barrier。埋点需要观察 publish/ready 时，先由算法自身的正确同步协议建立语义边界，再读取时间戳。

上线前在目标 GPU 上验证单调性、读取成本和生成的 SASS。若工具链不支持或读取代价不可接受，退回同一 writer 内的 `clock64()` 差值，并放弃未经校准的跨 SM 排序。

### 与 PM/CUPTI/Nsight 对齐

在 `KERNEL_ENTER/EXIT`、`ITER_BEGIN/END` 附近保留锚点。离线使用已知 launch/iteration 窗口进行线性对齐，保留原始时间和转换误差。不同工具的 timestamp domain 未经校准时，不做纳秒级因果断言。

### 多 GPU

每个 device 保留独立时钟域。使用 host correlation、通信 post/ready 对或显式校准事件对齐。只靠两个 GPU 的 `%globaltimer` 数值无法证明先后关系。

## 7. 编译级别和过滤

建议四档：

| 级别 | 内容 | 用途 |
|---|---|---|
| 0 | 代码编译期移除 | release 性能 |
| 1 | kernel/iteration/task start-end；固定路径可用稠密 timing row | 低开销总览和单算子拆段 |
| 2 | 带 task/executor/stage/occurrence 的 queue、pipeline、barrier、buffer 事件 | 常规 megakernel 归因 |
| 3 | load/use/store 边界、retry、fence、thread sample | 定向诊断 |

过滤维度包括：iteration/token、layer/op、task range、SM/worker、role、event class、每 N 次 occurrence。先用 level 1 找问题窗口，再定向打开 level 2/3。

推荐模式：

```cpp
template<bool TraceEnabled>
__device__ inline void trace_event(...);

if constexpr (TraceEnabled) {
  // selected writer only
  trace_event(...);
}
```

release build 检查 SASS 或至少检查编译产物，确认 trace 分支、buffer 参数和额外寄存器已经消失。

## 8. 离线重建

### 8.1 排序规则

先按 writer sequence 校验局部顺序，再按校准后的 global timestamp 合并。时间戳相同或误差范围重叠时，不凭数组位置决定跨 writer 顺序；依赖顺序由 flow/event graph 决定。

### 8.2 Perfetto/Chrome Trace 映射

- process：GPU/device。
- thread/lane：SM、worker 或 warp-role。
- slice：task 或 stage 的 begin/end 区间。
- flow：publish 到 ready/consume 的依赖。
- counter：queue depth、outstanding task、buffer occupancy、barrier arrivals。
- instant event：overflow、cancel、error、phase change。

同一个 task 的 load/compute/store 可以使用嵌套 slice；跨 role 时使用 flow，不要制造跨 lane 的假嵌套。

### 8.3 事件完整性校验

解析器至少检查：

- `writer_id < writer_count`，映射表覆盖全部 writer，且不存在两个实际 writer 共用同一 ID；
- 每个 writer 的 timestamp/sequence 单调性；
- begin/end 配对和合法嵌套；
- task 状态只走合法转移；
- publish 之前没有合法 consumer start，除非协议允许 streaming；
- buffer `(resource_id, generation)` acquire/publish/reclaim 闭合；
- barrier phase 不倒退，参与者和 expected count 一致；
- flow 的 producer/consumer 存在；
- dropped 为零，或报告分析受影响的范围。

trace invariant 失败时，先修 trace 或算法状态机。不要继续用损坏的时间线做性能结论。

## 9. 派生指标

### 9.1 稠密 timing row 的聚合

设参与 writer 集合为 `P`，阶段 `i` 的入口和出口分别是 `t[b,i]`、`t[b,i+1]`。先在同一 writer 内做差：

```text
duration_i(b) = t[b,i+1] - t[b,i]
```

对 `duration_i(b)` 报告 p50、p95、p99 和 max。再报告跨 writer 的形状：

```text
entry_spread_i      = max_b t[b,i]   - min_b t[b,i]
exit_spread_i       = max_b t[b,i+1] - min_b t[b,i+1]
stage_envelope_i    = max_b t[b,i+1] - min_b t[b,i]
completion_front_i  = max_b t[b,i+1] - max_b t[b,i]
```

`completion_front_i` 只表示最晚完成前沿相对最晚开始前沿推进了多少。两个 `max` 可能来自不同 writer，因此它既不是逐 writer duration，也不是整个阶段的 envelope。不要把它命名为 `segment_time` 或 `compute_time`。

例如，writer A 的阶段是 `[0,100]`，writer B 是 `[90,95]`。`completion_front=100-90=10`，但 A 的 duration 是 100，B 是 5，stage envelope 是 100。只报告 10 会掩盖真正的长尾。

零值或无效 slot 必须先过滤，而且同一 duration 的入口、出口要来自同一个有效 writer。每个 iteration 输出参与数、缺失数和无效原因；最后保留 iteration 分布，不能只对所有数据求一个 mean。

### 9.2 preload、入口偏斜和诊断 barrier

自然执行建议记录：

```text
START -> PRELOAD_READY -> COMPUTE_BEGIN -> ... -> TASK_END
```

`PRELOAD_READY - START` 包含 writer 自身的入口偏斜和 preload wait。若需要把两者拆开，增加一次 barrier-normalized 诊断运行：

```text
PRELOAD_READY -> GRID_ARRIVE -> grid.sync -> GRID_RELEASE -> COMPUTE_BEGIN
```

由此计算：

```text
arrival_skew = max(GRID_ARRIVE) - min(GRID_ARRIVE)
wait_b       = GRID_RELEASE[b] - GRID_ARRIVE[b]
release_skew = max(GRID_RELEASE) - min(GRID_RELEASE)
```

`PreloadSync=false` 是自然执行，用于保留 overlap；`PreloadSync=true` 是反事实诊断，会改变 cache、竞争、调度和流水，不能作为生产时延。两种模式分别存档和命名。

使用 `cooperative_groups::this_grid().sync()` 前，必须满足 cooperative launch 和设备支持，计算实际寄存器、shared memory、block size 下的驻留上限，并证明所有参与 CTA 能同时驻留。所有参与 thread 都要到达同一个 barrier generation；block 级早退、条件分支或只让部分 block 参与都可能死锁。

### 9.3 task 生命周期和 megakernel 指标

设同一 task 的时间戳为：

```text
t_ready, t_enqueue, t_dequeue, t_start, t_end, t_publish, t_retire
```

计算：

```text
dependency_to_queue = t_enqueue - t_ready
queue_delay         = t_dequeue - t_enqueue
dispatch_delay      = t_start - t_dequeue
service_time        = t_end - t_start
publish_tail        = t_publish - t_end
retire_tail         = t_retire - t_publish
task_latency        = t_publish - t_ready
```

生产者 `p` 和消费者 `c`：

```text
dependency_gap = c.t_ready - p.t_publish
consumer_gap   = c.t_start - p.t_publish
```

barrier `b`：

```text
barrier_skew = max(arrive_i) - min(arrive_i)
wait_i       = release_i - arrive_i
```

worker `w` 在窗口 `W` 内：

```text
busy_fraction = union(active_task_intervals_w) / duration(W)
idle_gap_max  = max(gap between active intervals)
```

不要直接把重叠 task 时间相加计算 busy fraction。对于 load/compute overlap，分别计算交集、并集和 uncovered wait：

```text
overlap_ratio = duration(load ∩ compute) / min(duration(load), duration(compute))
```

还应输出：

- task/stage 的 p50、p95、p99、max；
- 同一 task 在 SM/worker 间的方差和 max/min；
- scheduler active time / worker useful time；
- steal 成功率、平均 probes、backoff 占比；
- queue depth 随时间和最大值；
- pipeline fill、steady state、drain 三段耗时；
- 每个 buffer generation 的持有时间和峰值并发；
- critical path 上各类 wait 的贡献。

## 10. critical path

用 task dependency、worker serial order 和同步 flow 建立事件 DAG。节点权重为执行或等待区间，求最长路径。报告 critical path 时保留语义：

```text
layer 11 attn tile 3 compute
 -> output publish fence
 -> layer 11 o_proj ready propagation
 -> queue wait
 -> o_proj compute
```

总时长最大的 task 不一定在 critical path 上；它可能与别的工作完全重叠。优化优先级按 critical-path contribution，而不是按累计 task time 排名。

## 11. 扰动评估

每个 trace 级别都测量：

- trace-off latency；
- trace-on latency；
- event count 和写入 bytes；
- registers、shared memory、occupancy 是否变化；
- scheduler/task 顺序是否改变；
- dropped records。

先定义可接受开销，不使用通用固定百分比。若 level 1 已改变 task 顺序或长尾，减少 writer、缩小采样窗口或只记录指定 SM。任何最终性能数字都来自 trace-off build。

## 12. 最小验收

一套可用的 megakernel trace 至少满足：

- 能还原任意一个采样 task 的 ready、start、end、publish；
- 能区分 queue wait、pipeline wait 和 barrier wait；
- 能按 SM/worker 计算 busy/idle 和长尾；
- 能把 producer/consumer 依赖画成 flow；
- 能对齐一个 PM Sampling 窗口；
- 能在编译期完全关闭；
- parser 会拒绝不完整、overflow 或 schema 不匹配的 trace。
