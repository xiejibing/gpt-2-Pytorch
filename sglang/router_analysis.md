# SGLang Router：服务发现、负载与缓存感知路由、横向扩展

本文整理此前关于 SGLang Router 的讨论，按“发现引擎 → 判断可用性 → 请求分桶 → 选择引擎 → 维护缓存视图 → 扩展 router”的顺序展开，并修正讨论中不够准确的表述。

> **范围与版本**：以本地代码 `fd7a53408b` 为依据，主要分析 `--chat-routing reorg` 路径。不要将这里的配置、默认值和算法直接套用于 legacy 路径。文中的数值例子用于解释机制，不是压测结果或通用部署推荐。

## 目录

1. [整体架构与请求路径](#1-整体架构与请求路径)
2. [服务发现：router 怎么知道 Pod IP](#2-服务发现router-怎么知道-pod-ip)
3. [与 llm-d-router 服务发现的底层区别](#3-与-llm-d-router-服务发现的底层区别)
4. [运行时健康判断与熔断](#4-运行时健康判断与熔断)
5. [LoadStat：引擎主动汇报什么](#5-loadstat引擎主动汇报什么)
6. [长短上下文分桶](#6-长短上下文分桶)
7. [Admission：先判断谁有资格接请求](#7-admission先判断谁有资格接请求)
8. [Cache-aware：A 和 B 怎么选](#8-cache-awarea-和-b-怎么选)
9. [Prefer 与 balanced 的权衡](#9-prefer-与-balanced-的权衡)
10. [Power-of-two：B 怎么选](#10-power-of-twob-怎么选)
11. [KV 缓存索引：粒度、维护与哈希表](#11-kv-缓存索引粒度维护与哈希表)
12. [多 router、多引擎下的横向扩展](#12-多-router多引擎下的横向扩展)
13. [实践调优与关键边界](#13-实践调优与关键边界)
14. [源码阅读索引与讨论勘误](#14-源码阅读索引与讨论勘误)

## 1. 整体架构与请求路径

SGLang Router 不只是把请求轮询到 Pod。它同时使用三类信息：

| 信息 | 回答的问题 | 主要来源 |
| --- | --- | --- |
| 引擎清单与身份 | 有哪些引擎，它们的地址、模型、角色是什么 | 静态 URL、Kubernetes EndpointSlice、`/server_info` |
| 健康与负载 | 能不能访问，还能不能接更多请求 | 请求结果、LoadStat、router 本地 in-flight |
| 缓存位置 | 哪个引擎已有当前请求的前缀 KV | KV events、本地索引或外部 indexer |

一次请求可以概括为：

```text
请求进入 router
  → 预处理、渲染、按需 tokenize
  → 根据长度和 SLO 偏好得到可用 bucket 的尝试顺序
  → 在 bucket 的引擎组内选择：
       admission：是否达到配置的负载上限
       policy：cache_aware / power_of_two / session_aware
  → 选择 unified 引擎，或一对 prefill/decode 引擎
  → 转发请求并维护 in-flight、熔断结果
  → 满足重试条件时排除失败引擎，重新尝试
```

P/D 分离时，prefill 引擎把 KV 直接传给 decode 引擎；router 的缓存索引只存位置元数据，不搬运 KV tensor。

下面几层不能混为一谈：

- **发现与 readiness**：决定哪些引擎进入候选池。
- **熔断**：处理运行时访问故障。
- **Admission**：根据配置的上限排除过载引擎。
- **路由策略**：在可选引擎之间权衡缓存收益与负载。

## 2. 服务发现：router 怎么知道 Pod IP

### 2.1 Kubernetes 路径

当前这条实现的关键对象是 **EndpointSlice**，不是通过请求 Service VIP 来随机找后端。

```text
Pod 状态 / Service selector 变化
  → Kubernetes 控制器更新 EndpointSlice
  → router watch EndpointSlice
  → 读取 endpoint.addresses 和端口
  → 构造 http://PodIP:port
  → 访问该引擎的 /server_info
  → 注册为可路由 worker
```

例如，EndpointSlice 给出的地址是 `10.0.1.23`、端口是 `30000`，router 最终直接连接：

```text
http://10.0.1.23:30000
```

因此，“router 如何知道 Pod IP”的直接答案是：**Kubernetes 把后端地址发布到 EndpointSlice，router 通过 Kubernetes API 的 watch 获取它。**

实际部署需要对应的 EndpointSlice 读取/watch 权限，以及 router 到引擎 HTTP、事件发布端口的网络可达性。

### 2.2 如何处理增删与多个 EndpointSlice

同一个 Service 可以有多个 EndpointSlice，更新期间同一个后端也可能重复出现。

router 保存各 slice 的视图，再对它们的**并集**做差异比较。因此：

- 一个地址从某个 slice 消失，不代表应立即删除 worker；它可能还在另一个 slice 中。
- 只有整体发现视图发生变化，才生成相应的 worker 增删等事件。
- 有 Pod UID 时，worker 身份使用 namespace 与 UID，而不只用易复用的 IP。

### 2.3 发现地址不等于已完成注册

EndpointSlice 告诉 router “去哪里找”；`/server_info` 告诉 router “找到的是什么”。

后者用于确认模型、P/D 角色、bootstrap 端口、事件端点等元信息。发现阶段给出的角色是初始信息，引擎自报信息用于后续解析。

暂时无法完成解析的 worker，有周期性的重试协调，当前间隔为 30 秒。不能把这个协调周期理解成“每 30 秒对所有健康引擎做一次请求级健康检查”。

### 2.4 静态地址路径

也可以通过 `--worker-urls` 等方式提供地址，不依赖 Kubernetes。这时没有 EndpointSlice readiness 这一层，但仍有引擎信息解析、运行时熔断等机制。

源码：[discovery/k8s.rs](src/discovery/k8s.rs)、[static_urls.rs](src/discovery/static_urls.rs)、[workers/manager.rs](src/workers/manager.rs)。

## 3. 与 llm-d-router 服务发现的底层区别

以下比较针对讨论时读取的本地 `llm-d-router` 实现，不泛指所有 llm-d 版本或可插拔发现后端。

| 维度 | SGLang Router 当前发现路径 | llm-d-router 所读实现 |
| --- | --- | --- |
| 核心资源 | EndpointSlice | InferencePool 与 Pod |
| 后端集合来源 | EndpointSlice 中的 endpoints | InferencePool selector 匹配的 Pod |
| 地址来源 | `endpoint.addresses` | `pod.Status.PodIP` |
| 端口来源 | EndpointSlice 端口 | pool 的 `targetPorts` |
| 控制机制 | EndpointSlice watcher 与视图并集差异 | controller-runtime 的 reconciler 与 datastore |
| 数据平面角色 | 自身承接并转发请求 | 作为 EPP 与网关/Envoy 请求处理路径配合 |

### Ready 判断有什么不同

**SGLang Router 的 EndpointSlice 路径：**

```text
conditions.ready == false → 不使用
conditions.ready == true 或未设置 → 发现层面允许
```

**所读 llm-d-router 的 Pod 路径：**

```text
Pod 没有 deletionTimestamp
且 Pod Ready condition == True
```

两者最终都借助 Kubernetes 的就绪信息，但读取的 API 对象、缺失状态的处理方式不同。SGLang Router 后续还会解析 `/server_info`，并在运行中应用熔断；这不是 EndpointSlice readiness 本身的功能。

llm-d-router 阅读入口：`pkg/epp/controller/pod_reconciler.go`、`pkg/epp/controller/inferencepool_reconciler.go`、`pkg/epp/util/pod/pod.go`、`pkg/epp/datastore/datastore.go`。

## 4. 运行时健康判断与熔断

### 4.1 已有 Kubernetes Ready，为什么还要熔断

Kubernetes Ready 是控制面提供的状态，不能覆盖所有请求时刻的故障。例如：

- Pod 尚未被摘除，但 HTTP 服务已经断连。
- router 到某个引擎的网络出现故障。
- 推理服务无响应，但 readiness 还未更新。

熔断利用**真实请求结果**快速停止继续向故障地址发请求，避免大量请求积压和反复超时。它不是负载均衡，也不负责重启 Pod。

### 4.2 三种状态

| 状态 | 语义 | 普通请求是否允许 |
| --- | --- | --- |
| Closed | 电路闭合，正常使用引擎 | 允许 |
| Open | 电路断开，暂时隔离引擎 | 冷却期内拒绝 |
| HalfOpen | 冷却后试探是否恢复 | 只允许一个在途试探 |

默认失败阈值为 3，冷却期为 30 秒。

```text
Closed
  ├─ 成功：清零失败计数
  └─ 失败累计达到阈值 → Open

Open
  ├─ 冷却未结束：拒绝
  └─ 冷却结束后，下次 acquire → HalfOpen，放行一个试探请求

HalfOpen
  ├─ 成功 → Closed
  ├─ Failure → 通常立即重新 Open
  └─ Neutral 响应 → Closed，说明服务已能响应
```

HalfOpen 失败通常立即重新 Open，是因为进入 HalfOpen 时没有清零之前已达阈值的失败计数。

**恢复不是后台定时发探针**：这里是惰性转换，由后续请求获取许可时触发。筛选候选使用不占用试探名额的 `would_allow()`，实际发送才调用 `acquire()`。

### 4.3 什么结果会计为失败

当前 HTTP 分类：

| 结果 | 熔断处理 |
| --- | --- |
| 503、429、500 | Neutral，不累计新的故障失败 |
| 其他 5xx，例如 502、504 | Failure |
| 非 5xx 响应 | Success，表示服务可响应，不代表业务请求成功 |

网络错误、超时等也会走相应的故障路径。流式请求还有基于流结束原因的结果处理，不能只看最初返回的 HTTP 头。

Neutral 在 Closed 中不清零已有失败计数，在 Open 中也不会直接使其恢复；在 HalfOpen 中会关闭熔断。迟到的 Success 则可能把已经 Open 的熔断器重新关闭。

### 4.4 全池熔断时的特殊处理

如果一个模型的合格 worker 都被熔断，registry 会 **fail open**：重置这些熔断器并重新放行整个池。

这是可用性取舍，意味着“所有引擎都被判故障”不会形成永久封锁，但全池真故障时仍可能继续收到失败响应。

### 4.5 主动探针的开销问题

这条运行时机制主要是**被动熔断**，不是每个 router 对每个健康 worker 持续发 HTTP 探针。因此不能直接套用“router 数 × Pod 数 × HTTP 探针频率”的开销模型。

如果另行设计主动检查，可以只对被隔离引擎做低频探测，并复用同一恢复状态机；这是设计建议，不是这里已实现的行为。

源码：[circuit_breaker.rs](src/health/circuit_breaker.rs)、[proxy/mod.rs](src/proxy/mod.rs)、[workers/registry.rs](src/workers/registry.rs)。

## 5. LoadStat：引擎主动汇报什么

### 5.1 它是负载快照，不是存活判决

引擎 scheduler 通过 ZMQ PUB 发布每个 DP rank 的 `LoadStat`。主要字段包括：

| 字段 | 含义 |
| --- | --- |
| `num_running_reqs` | 当前运行请求数 |
| `num_waiting_reqs` | 排队请求数 |
| `num_tokens` | 已使用 KV token 数 |
| `max_total_num_tokens` | KV token 容量 |
| `num_waiting_uncached_tokens` | 排队请求尚需 prefill 的 uncached token |
| `num_total_tokens` | 已使用 KV 加排队请求 token 的统计 |
| `max_running_requests` | scheduler 的运行请求容量 |
| `total_prefill_uncached_tokens` | 累计已处理的 uncached prefill token |
| `total_prefill_busy_us` | 累计 prefill 有效忙碌时间，单位微秒 |

发布是 opt-in，需要配置 `--load-publish-endpoint`，并满足该版本 KV publisher 等相关配置条件；不是所有引擎默认都会发布。

### 5.2 和 liveness probe 的区别

| | LoadStat | Kubernetes liveness probe |
| --- | --- | --- |
| 回答 | 忙到什么程度 | 是否满足存活检查 |
| 结果 | 请求数、token、容量等数值 | 成功/失败 |
| 使用者 | router 的负载感知逻辑 | kubelet |
| 直接后果 | 影响选路、admission | 连续失败可能重启容器 |

**LoadStat 超时不等于熔断，也不等于 Pod 被重启。** 它主要让上报负载变成未知，之后由各层按自己的降级规则处理。

### 5.3 没有请求时还发吗

会。scheduler 的 batch 后路径、等待期间的刷新路径和完全空闲路径都可触发发布。

实现会限频和去重，未变化的统计以约 1 秒的心跳间隔重发；这依赖 scheduler 能持续运行，不是独立线程保证的严格定时器。scheduler 卡住时，发布也可能停止。

router 负载新鲜度窗口当前为 5 秒；要求的 rank 缺失或过期时，不能把缺失值当成零负载。

### 5.4 负载未知时，不同层的处理不同

| 使用位置 | 未知时的行为 |
| --- | --- |
| Admission 某项检查 | 跳过该未知指标的检查 |
| P2C 两个候选的比较 | 一方无新鲜原生负载时，双方退回 router 本地 in-flight |
| Balanced 的 A/B 比较 | 一方指标未知时，保留 A |

源码：[load_publisher.py](../python/sglang/srt/managers/scheduler_components/load_publisher.py)、[scheduler.py](../python/sglang/srt/managers/scheduler.py)、[engine_reported_load.rs](src/state/load_monitor/engine_reported_load.rs)。

### 5.5 Waiting uncached tokens 是谁算的

**由引擎统计或估算，再通过 LoadStat 上报**，字段全名为 `num_waiting_uncached_tokens`。它是现有队列尚需执行的 prefill 工作量，不是排队请求的全部输入长度。

引擎在 `get_num_waiting_uncached_tokens()` 中分情况处理：

| 队列状态 | 计算方式 |
| --- | --- |
| 已做 prefix match | `max(0, 请求长度 − 已匹配前缀)`，并扣除相应可从存储恢复的区间 |
| 尚未做 prefix match | 用近期缓存命中率估算：`int(请求长度 × (1 − 命中率))` |
| 存在 chunked prefill 请求 | 额外加上 `max(0, 请求长度 − 已处理前缀长度)` |
| decode-only 引擎 | 该函数返回 0 |

例如，队列里两个请求都已完成前缀匹配，且没有额外存储命中：

```text
请求 R1：输入 8,000，匹配前缀 6,000 → 待计算 2,000
请求 R2：输入 4,000，匹配前缀 1,000 → 待计算 3,000
合计 waiting_uncached_tokens = 5,000
```

若尚未做匹配、近期命中率为 75%，则这两个请求的估计工作量是 `(8,000 + 4,000) × 25% = 3,000` token，而不一定是真实的 5,000。

不要和 balanced 中的另一项混淆：

- `pending_prefill_tokens(engine)`：来自引擎上报，描述**已在排队的请求**。
- `uncached_tokens(engine)`：router 根据前缀信号估算，描述**本次待路由请求**放到该引擎后的新增工作量。

源码：[load_inquirer.py](../python/sglang/srt/managers/scheduler_components/load_inquirer.py)。

### 5.6 Total prefill busy time 怎么算

`total_prefill_busy_us` 是每个 scheduler 的累计计数，初始为 0。符合统计条件的 prefill step 处理完成后，在 `_record_step_counters()` 中累加：

```text
step_us = int((结束时间 − 修正后的开始时间 − 暂停时间) × 1,000,000)

total_prefill_busy_us += step_us
total_prefill_uncached_tokens += batch.extend_num_tokens
```

只统计代码判定为 `is_extend_without_speculative()` 的 prefill step；纯健康检查 batch 和非正计时间隔会跳过。对应 token 与 busy time 在同一条件下更新。

**时间边界不是 CUDA event：**

- `batch.launch_ts`：scheduler 准备发起 forward 时，用 `time.monotonic()` 记录。
- `end_ts`：该 batch 的结果处理及部分收尾完成后，进入计数逻辑时记录。
- 暂停时间：从计时间隔中扣除显式 pause 窗口的重叠部分。

为避免 overlap 执行重复计时，开始时间还要结合上一次 prefill 的结束时间修正：

| 情况 | 本步计时起点 |
| --- | --- |
| 尚无上一次 prefill 结束时间 | 本步 launch 时间 |
| 连续 prefill：迭代相邻、无 idle gap、前一步同为 prefill | 上一次 prefill 结束时间 |
| 非连续 prefill：中间有 idle、decode 等 | `max(本步 launch 时间, 上一次 prefill 结束时间)` |

例如连续两个 prefill batch 有重叠：

```text
P1：launch 0ms  ───────── 结果处理结束 100ms
P2：     launch 60ms ─────────── 结果处理结束 160ms

不能直接相加：100ms + 100ms = 200ms，重叠区间被算了两次
实际累加：  (100 − 0) + (160 − 100) = 160ms
```

若之后空闲，下一步到 1,000ms 才 launch、1,100ms 处理结束，则这一新步骤只计约 100ms，不把中间空闲算进去。连续 prefill 使用完成边界，也会包含其间的调度等开销。

因此这是 **scheduler 视角的 prefill 有效忙碌时长估计**，不是纯 GPU kernel 时间之和，也不是引擎启动至今的墙钟时间。

源码：[scheduler.py](../python/sglang/srt/managers/scheduler.py)、[pause_state.py](../python/sglang/srt/managers/scheduler_components/pause_state.py)。

### 5.7 Estimated prefill queue time 怎么算

**`estimated_prefill_queue_ms` 由 router 计算，不是引擎直接算好上报。** 数据流是：

```text
引擎统计队列工作量、累计处理 token、累计 prefill busy time
  → LoadStat
  → router 对相邻两次上报的累计值做差
  → 估计处理速度
  → 用当前积压工作量除以速度
```

单个 rank 的公式：

```text
Δtokens  = 本次 total_prefill_uncached_tokens − 上次值
Δbusy_us = 本次 total_prefill_busy_us − 上次值

prefill_tokens_per_s = Δtokens / Δbusy_us × 1,000,000

estimated_prefill_queue_ms
    = num_waiting_uncached_tokens / prefill_tokens_per_s × 1,000
```

分母是 **prefill 忙碌时间增量**，而不是两次上报之间的墙钟间隔；否则一次长空闲就会把估计计算速度拉低。

例如相邻两次上报间新增处理 12,000 token、prefill 忙碌 2 秒：

```text
估计速度 = 12,000 / 2 = 6,000 token/s
当前排队 = 4,000 uncached token
预计处理现有队列的时间 = 4,000 / 6,000 × 1,000 ≈ 667ms
```

多 DP rank 时，当前实现将各 rank 的排队 token 求和，将各 rank 的估计速度求和，再用总工作量除以总速度。这个聚合不精确建模 rank 之间的排队不均衡。

需要注意：

- 所需 rank 的原生负载必须新鲜、完整且容量有效；不满足时，该 worker 不提供这份原生调度负载。
- 各所需 rank 都要有前一份样本，且 token 与 busy time 计数都严格增加，才能得到这次速度估计；否则排队时间为未知。
- 没有新 prefill 的连续心跳也可能使速度样本不可用，并非无限沿用上一次有效速度。
- 它估计的是现有队列的处理时间，不包含本请求的完整新增计算，也不精确建模 batching、decode 干扰、队列次序和上下文长度的影响，不能等同于本请求 TTFT。

源码：[engine_reported_load.rs](src/state/load_monitor/engine_reported_load.rs)。

## 6. 长短上下文分桶

### 6.1 要解决什么

长 prompt 的 prefill 工作量、KV 需求可能远大于短 prompt。所有流量进入同一池，容易出现资源争用：短请求的 TTFT 被长请求的计算拖累，不同配置的引擎也难以各尽其用。

分桶提供的是**请求分类与引擎池隔离能力**，不是修改引擎内部调度算法。只有 bucket 实际对应不同资源池时，才形成资源隔离；若两个 bucket 指向同一批引擎，就不能获得真正的长短隔离。

### 6.2 如何判断请求能进入哪个桶

主要约束：

- `min_input_tokens` / `max_input_tokens`：输入长度。
- `max_context_tokens`：预计峰值上下文长度。
- 预计峰值通常依据输入长度加输出预算；缺少预计峰值时，桶匹配使用输入长度。

**Reorg 主要按原始输入 token 长度分桶，不是先减缓存命中后再分桶。**

### 6.3 匹配多个桶时怎么选

先得到所有长度兼容桶，再按以下键排序尝试：

```text
(SLO 偏好惩罚, input_capacity, rank, id)
```

`input_capacity` 取输入上限与上下文上限中更小者，没有上限的项视为无限大。

因此不是 `rank` 永远最高优先级。SLO 偏好相同的情况下，先尝试能容纳请求的较小容量桶。

TTFT/TPS 可通过请求头表达目标：

```text
x-sgl-ttft-slo-ms
x-sgl-tps-slo
```

桶内的 `ttft_ms`、`tokens_per_second` 是配置的能力描述，`slo_first` 等模式影响尝试顺序，不代表实时测量或严格 SLO 保证。

### 6.4 例子

假设配置两个资源池：

| 桶 | 输入上限 | 上下文上限 |
| --- | --- | --- |
| short | 4,096 | 8,192 |
| long | 未设 | 131,072 |

不考虑额外 SLO 排序时：

| 请求 | 行为 |
| --- | --- |
| 输入 2,000、输出预算 1,000 | 两桶都兼容，优先 short |
| 输入 2,000、输出预算 10,000 | 超过 short 上下文上限，只能 long |
| 输入 20,000、输出预算 2,000 | 超过 short 输入上限，只能 long |
| 输入 140,000 | 无桶兼容，返回 400 |

如果 short 内没有可准入引擎，而 long 也兼容，请求可 spillover 到 long。如果所有兼容桶都没有可用容量，则返回 503。

因此，short 和 long 的边界可以有重叠，以允许溢出；也可以通过最小输入长度等配置限制重叠，取决于隔离目标。

源码：[buckets_reorg.rs](src/buckets_reorg.rs)、[factory.rs](src/policies_reorg/factory.rs)、[chat/reorg.rs](src/server/routes/chat/reorg.rs)。

## 7. Admission：先判断谁有资格接请求

### 7.1 它是门槛，不是打分

Admission 回答：

> 这个引擎当前是否已经达到我配置的上限？

达到任一生效上限，就排除该引擎。它不负责在多个合格引擎之间选最好者，也不负责 Kubernetes 重启。

| 配置 | 当前值 | 拒绝条件 |
| --- | --- | --- |
| `max_waiting_requests` | 上报 waiting requests | 当前值 >= 上限 |
| `max_pending_prefill_tokens` | 上报 waiting uncached tokens | 当前值 >= 上限 |
| `max_inflight_requests` | 本 router 的 in-flight | 当前值 >= 上限 |
| `max_running_usage` | running requests / running capacity | 比例 >= 上限 |
| `max_kv_usage` | `num_total_tokens` / KV capacity | 比例 >= 上限 |

**注意 `max_kv_usage` 的实际口径**：这里用 `num_total_tokens`，包括排队请求 token 的统计，不只是设备上已分配 KV 的 `num_tokens`。不要直接等同于 GPU 显存使用率，也不要和 P2C decode 比较使用的已用 KV 口径混淆。

### 7.2 阈值需要手动配置吗

想启用某项限制，就需要配置。五项默认都是 `None`，即不检查，并没有自动学习阈值。

支持全局 CLI 默认值，例如：

```text
--max-kv-usage
--max-running-usage
--max-waiting-requests
--max-pending-prefill-tokens
--max-inflight-requests
```

Bucket 文件的引擎组可以覆盖对应项，未指定项继承默认值。使用率必须在 `(0, 1]`，计数上限必须为正。

### 7.3 例子

假设 `max_waiting_requests = 16`：

```text
引擎 A：waiting = 20，prefix 命中 90% → 拒绝
引擎 B：waiting = 5， prefix 命中 60% → 通过
```

即使命中最多的是 A，也不能因为 cache-aware 而绕过该限制。

### 7.4 “硬门槛”不等于严格容量保证

这里的“硬”指**达到上限后不能靠评分补偿**，但检查只观察快照，不做原子容量预留：

- 多个并发请求可能同时看见低于上限。
- 新请求自身可能很大，把引擎推过阈值。
- 负载上报有延迟。
- 指标未知时，对应检查 fail open。

所以它不是严格配额系统。尤其 `max_inflight_requests` 是**每个 router 自己的计数**，多个 router 的值不会自动汇总成引擎全局限制。

源码：[admission.rs](src/policies_reorg/admission.rs)。

## 8. Cache-aware：A 和 B 怎么选

### 8.1 为什么不能只看缓存或只看负载

纯 cache-aware 会把热点前缀流量集中到少数引擎；纯 load-aware 可能不断打散同前缀请求，增加重复 prefill。

实现把选择拆成两个对象：

- **A：缓存亲和首选引擎**。
- **B：从其余引擎中挑出的负载感知备选引擎**。

A、B 都是**一个选中结果**，不是两个预先固定的 Pod 池。B 也可能持有缓存，只是它不是最终的 A。

### 8.2 A 的生成

```text
查询各引擎的 prefix 命中
  → 过滤命中太少的引擎
  → 按 uncached token 升序排序
  → 命中量相同再比较 prefill 压力，最后按身份打破平局
  → 截断 top-K
  → 检查候选的 admission
  → 取排序最靠前且通过的引擎，作为 A
```

默认命中门槛：

- 必须有非零命中。
- 至少匹配约 1,024 token。
- 若配置了最小命中比例，也需满足。

默认候选数上界：

```text
K = min(N, 32, max(8, ceil(0.05 × N)))
```

实际候选数还受符合命中门槛的引擎数限制。`N` 是本次参与该组选择的引擎数，而非集群所有 Pod 数。

若信号返回 `m` 个匹配 block、请求共 `q` 个 block，路由策略按比例估算：

```text
matched_tokens ≈ input_tokens × m / q
uncached_tokens = input_tokens - matched_tokens
```

这是估计，不是逐 token 精确核算缓存量。

#### 排序、top-K 与最终选一个的先后关系

**先按联合规则排好序，再截取 top-K；不是先取 top-K，再按负载重新排一遍。** prefill 压力只能在 uncached token 数相同时打破平局，不能让命中更差的 worker 直接超过命中更好的 worker。

例如三台 worker 都符合命中门槛，且都有可用的排队时间估计：

| Worker | 本请求 uncached token | 预计 prefill 排队时间 |
| --- | ---: | ---: |
| W1 | 1,000 | 2,000ms |
| W2 | 2,000 | 100ms |
| W3 | 1,000 | 500ms |

排序结果是 `W3 → W1 → W2`。W3 和 W1 的命中量相同，所以 W3 更优；W2 即使更空闲，也不能仅凭低负载越过 W1。

假设最终 top-K 有 10 个 worker：

```text
排序：W3 → W1 → W7 → …… → W9

10 个全部通过 admission → A = W3
只有 W3 被拒绝          → A = W1
W3、W1 都被拒绝         → A = W7
```

Admission 不改变顺序。这里不再随机抽样，也不在 top-K 内做一次 P2C。当前实现先检查整批 cache 候选，再取通过者中的第一个。

#### Prefill 压力具体怎么比较

主要依据 LoadStat，按下列字典序比较，越小越优：

```text
estimated_prefill_queue_ms（被比较的双方都有才比）
→ num_waiting_uncached_tokens
→ num_waiting_reqs
→ num_running_reqs
→ 本 router 的 in-flight
```

例如命中相同的 P1 排队 12,000 token、估计速度 24,000 token/s，预计为 500ms；P2 排队 8,000 token、估计速度 8,000 token/s，预计为 1,000ms。此时选 P1，即使它排队 token 更多。若双方无法比较预计时间，就从排队 token 开始比，此时 P2 更优。

这批 cache 候选使用 `CandidateLoads` 统一比较口径：**只要其中一个候选缺少新鲜、完整的原生调度负载，整批就退回按本地 in-flight 排序**，而不是把缺失值当零。若原生负载齐全、只是时间估计缺失，则仍可比较后续的 token 和请求数。

时间、队列工作量与忙碌时间的计算见第 5.5～5.7 节。这一步是选 A 时的同命中量排序，与第 9 节 balanced 最后比较 A/B 的指标不同。

### 8.3 B 的生成

从当前组引擎中排除：

- 已选中的 A。
- 已被 admission 拒绝的候选。

其余引擎经过 admission 后，由 `power_of_two` 选择 B。**不是把整个 cache top-K 都排除**：top-K 中通过 admission、但没成为 A 的其他引擎，也可进入 B 的池子。

### 8.4 没有 A 怎么办

例如新前缀、无有效前缀信号、命中不足，或命中候选都被拒：

```text
A 不存在 → 直接使用 B
```

此时 prefer 和 balanced 行为相同，不存在两者比较。

源码：[cache_aware.rs](src/policies_reorg/cache_aware.rs)。

## 9. Prefer 与 balanced 的权衡

### 9.1 Prefer：合格就保持缓存亲和

```text
有 A → 返回 A，不再选 B
没有 A → 选 B
```

核心是：**只要缓存首选还没达到 admission 上限，就优先复用缓存。**

负载并非完全不参与：候选命中量相同时会用负载打破平局，admission 也可检查负载；但不会再做 A 与 B 的相对负载权衡。

### 9.2 Balanced：缓存首选太忙时让位

先选 A，再从其余引擎中选 B。只有同时满足以下两个条件才改选 B：

```text
load(A) - load(B) > load_gap
load(A) > load_factor × load(B)
```

默认 `load_factor = 2`，gap 随指标不同而变化。

| 情况 | 决策 |
| --- | --- |
| 无 A | 使用 B |
| 有 A、B，两个条件同时满足 | 使用 B |
| 有 A、B，但条件不全满足 | 使用 A |
| 有 A，但任一方负载指标未知 | 使用 A |
| 有 A，但没有可用 B | 使用 A |

其他非“无候选/准入失败”的错误仍可能向上传播，不能笼统理解为所有错误都保留 A。

### 9.3 Balanced 的 load 用什么指标

由 `balanced_by` 指定，**不是将 KV、排队、运行数加权成一个综合分数**。

| 配置 | `load(engine)` | 默认 gap |
| --- | --- | --- |
| `prefill_tokens`，默认 | 已排队 uncached token + 本请求在该引擎上还需计算的 token | 1,024 token |
| `running_requests` | 引擎上报的当前运行请求数 | 4 个请求 |

默认指标把缓存收益折算成新增工作量：

```text
load(A) = pending_prefill_tokens(A) + uncached_tokens(A)
load(B) = pending_prefill_tokens(B) + uncached_tokens(B)
```

若 B 也有命中，也会扣除 B 的缓存收益。批量输入时，代码将最长 prompt 的前缀收益扣到总输入工作量上；下面仅用单 prompt 举例。

`running_requests` 不加本请求，也不量化缓存收益。Balanced 的这一步在缺数据时不会改用 router in-flight，而是保留 A。

### 9.4 三个数值例子

假设 prompt 共 8,000 token，A 命中 6,000，B 无命中；使用默认 prefill 指标、factor 2、gap 1,024。

| 场景 | A 已排队 | A 新算 | load(A) | B 已排队 | B 新算 | load(B) | 决策 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A 很空闲 | 1,000 | 2,000 | 3,000 | 500 | 8,000 | 8,500 | A |
| A 稍忙 | 9,000 | 2,000 | 11,000 | 500 | 8,000 | 8,500 | A |
| A 严重积压 | 30,000 | 2,000 | 32,000 | 500 | 8,000 | 8,500 | B |

第二行虽然差值 `2,500 > 1,024`，但 `11,000 < 2 × 8,500`，所以仍选 A。

第三行差值与倍数都满足，选择 B：宁可重新 prefill，也不继续压在热点引擎上。

这个数值是**工作量代理指标**，不是精确等待时间。不同硬件、上下文和 batching 下，同样的 token 数不一定对应同样耗时。

### 9.5 为什么两个条件都要有

- 绝对差避免两边都很空闲时，仅因比例大就放弃亲和。
- 倍数要求避免两边都很忙时，一个相对很小的差异就打散缓存。

这是“保持亲和的切换门槛”，不是记录上一次选择的完整迟滞状态机。

### 9.6 两种模式会自动切吗

不会。模式由配置确定，当前 reorg CLI 在未显式指定时使用 prefer。

Balanced 动态的是**每个请求选 A 还是 B**，不是运行中自动把配置从 prefer 改为 balanced。可按引擎组配置不同模式。

### 9.7 实践中什么时候选哪个

| 更倾向 prefer | 更倾向 balanced |
| --- | --- |
| 命中分布均匀，未见明显热点 | 命中集中，热点引擎积压而其他引擎空闲 |
| 希望减少重复 prefill | 交互流量，热点排队已经拖累 TTFT |
| Admission 已较好控制排队 | 固定上限难覆盖变化中的流量 |
| 缺少可靠负载指标，无法有效做 A/B 比较 | 具备新鲜、完整的负载上报 |

这不是绝对分类，应以本场景压测为准。引擎只有两个时，balanced 仍有意义：B 就是另一个可用引擎，并非一定要大集群。

`session_aware` 也复用类似 A/B 权衡，只是 A 来自会话绑定，而不是 prefix 命中。

源码：[affinity.rs](src/policies_reorg/affinity.rs)、[config/types.rs](src/config/types.rs)、[session_aware.rs](src/policies_reorg/session_aware.rs)。

## 10. Power-of-two：B 怎么选

### 10.1 不是找全局最空闲

```text
全部可选引擎先过 admission
  → 0 个：没有可准入引擎
  → 1 个：直接选择
  → 至少 2 个：均匀随机抽两个不同引擎，取其中负载更小者
```

例如 B 的备选池里有 20 个引擎，一次抽到 P3、P17，只比较这两个，并不遍历选出 20 个里面的全局最小值。

### 10.2 “负载更小”怎么比较

它采用字典序：前一项有差异就结束，只有相等才看下一项。

**Plain / prefill：**

```text
预估 prefill 排队时间（两边都有才比）
→ waiting uncached token
→ waiting request
→ running request
→ 本 router 的 in-flight
```

**Decode：**

```text
waiting request
→ running request
→ 已用 KV / KV 容量（双方容量已知才比）
→ 已用 KV token
→ 本 router 的 in-flight
```

若任一方缺少新鲜原生负载，两边都退回本 router 的 in-flight 比较。

注意：**选 B 的指标向量和 balanced 最后比较 A/B 的单项指标，不是同一个算法。**

### 10.3 为什么随机抽两个

随机性有助于缓解多个请求根据相似、滞后的快照一起涌向同一“最闲引擎”的问题。

只比较两个的排名开销是常数，但**整个选择流程不是 O(1)**：前面仍可能遍历引擎做 admission。经典 P2C 理论也不能直接当成这个复杂推理系统的性能保证。

源码：[power_of_two.rs](src/policies_reorg/power_of_two.rs)、[engine_ranking.rs](src/state/load_monitor/engine_ranking.rs)。

## 11. KV 缓存索引：粒度、维护与哈希表

### 11.1 Router 的树不等于引擎里的 KV cache

| | 引擎 radix cache | Router HashTree |
| --- | --- | --- |
| 用途 | 真正复用推理 KV | 判断缓存可能位于哪个引擎 |
| 内容 | token/prefix 到 KV 存储的关系 | block hash、worker/rank、持有层等元数据 |
| 是否持有 KV tensor | 是 | 否 |

Router 侧不是“一 token 一个节点”，而是 **block hash 链**。每个非根节点对应一个 block hash，block 大小与引擎 page size 对齐；page size 为 1 时才表现为单 token 粒度。

### 11.2 哈希如何对齐

普通 token 路径可简化为：

```text
H1 = SHA256(block1 的 token 编码)
H2 = SHA256(H1 的完整 digest + block2 的 token 编码)
H3 = SHA256(H2 的完整 digest + block3 的 token 编码)
```

链式哈希让相同 block 内容在不同前缀下产生不同标识。树中使用摘要截取的 i64，计算下一块时则使用完整摘要，不能拿 i64 代替完整 digest。

实际实现还处理 cache namespace、LoRA、bigram 等语义。Router 与引擎必须采用兼容的 tokenization、namespace 和 block size，否则会错误 miss。

Block size 从 worker 元信息学习；发生不兼容时会拒绝相关 KV 索引订阅，而不是默默用错误大小做匹配。这不应直接表述成“整个 worker 一定被路由池拒绝”。

### 11.3 一棵示意树

假设每块 4 token：

```text
root
 └─ h1  [W1、W2]
     └─ h2  [W1、W2]
         ├─ h3a [W1]
         └─ h3b [W2]
```

请求链为 `h1 → h2 → h3a`：

- W1 最长匹配 3 块。
- W2 最长匹配 2 块。
- 这份匹配结果再转换为 cache-aware 的候选信号。

### 11.4 如何维护：引擎事件为确认依据

```text
引擎缓存变化
  → ZMQ PUB 发布 KV event
  → router 按 worker/rank 订阅
  → 解码并经 pump 应用到本地索引
```

主要事件：

| 事件 | 索引动作 |
| --- | --- |
| `BlockStored` | 插入/更新链，记录 worker 与存储层持有关系 |
| `BlockRemoved` | 删除相应持有关系 |
| `AllBlocksCleared` | 清理对应发布者范围内的记录 |
| worker 从发现视图移除 | 取消订阅并清理该 worker 状态 |

存储层区分 device、host pinned、disk、external。设备层驱逐不应抹掉仍在 host 层的副本。

当前本地前缀深度查询可以把任意已持有层计作可命中，不能将“有缓存”直接等同于“KV 已在 GPU、无需回迁”。树虽记录层信息，这条深度选路并未完整定价各层回载成本。

此外，当前实现还有 **pending placement**、多模态 placement 等辅助信号，用于覆盖请求已发出、KV event 尚未确认等窗口。因此准确说法是：

> 确认缓存树由引擎事件维护，但完整的本地 prefix provider 不只依赖已确认事件。

### 11.5 尾块与精度

Hash 计算支持不满一页的尾块，不应一概说“尾块不参与”。能否匹配取决于请求哈希与已索引事件是否一致。

例如请求从 10 token 增长到 12 token、page size 为 4，第三块从 2 token 变成 4 token，第三块 hash 会变化；前两整块仍可匹配。策略再按 block 比例估 token，因此尾块附近尤其不能视为精确 token 计数。

### 11.6 为什么不用纯 hash table

**纯哈希表原则上可实现这类功能。** 例如：

```text
block_hash → {(worker, rank, tier) 等持有信息}
```

逐块查询并聚合每个 worker 的最长连续可复用前缀即可。当前独立 indexer 本身也使用了按 block hash 存储的结构。

现有树提供显式路径、前缀遍历、父子清理与快照导出；代价是父子维护、孤立链处理、剪枝及并发更新复杂度。

它也不是“树与哈希表二选一”：实现有 `by_hash` 反向索引，方便处理不带 parent 的移除事件，是**树加哈希索引**。

不能仅因 hash 编码了前缀，就对“某 worker 是否持有这一段前缀”直接二分：缓存元数据可能有驱逐、层迁移或事件缺口，必须先证明查询谓词具有单调性。保守方案仍需检查连续可复用条件。

没有从这里的实现证据得到“树一定优于哈希表”的结论，应把它视为具体数据模型与维护成本的取舍，而非算法上的必要条件。

源码：[tree.rs](src/state/kv_events/tree.rs)、[hash.rs](src/state/kv_events/hash.rs)、[prefix_provider.rs](src/state/kv_events/prefix_provider.rs)、[block_size_oracle.rs](src/state/kv_events/block_size_oracle.rs)。

## 12. 多 router、多引擎下的横向扩展

### 12.1 本地索引模式：每个副本各维护一份

```text
W1 KV/Load PUB ──→ Router 1：本地索引、负载表、in-flight、熔断
              └─→ Router 2：本地索引、负载表、in-flight、熔断

W2 KV/Load PUB ──→ Router 1
              └─→ Router 2
```

每个 router 对自己发现并管理的 worker/rank 订阅所需事件。若多个副本管理同一完整引擎池，就是全量复制的多对多关系，不是副本间自动分片。

ZMQ PUB 支持多个订阅者，但**不意味着 fan-out 没有成本，也不保证所有订阅者永远不丢事件**。

### 12.2 横向扩展解决与没解决什么

假设 R 个 router，E 个引擎，每引擎 D 个发布 rank：

| 项目 | 大致随什么增长 |
| --- | --- |
| 订阅连接总量 | `R × E × D × 所需流类型数` |
| 引擎发给所有 router 的事件流量 | 随 R 增长 |
| 每个 router 的事件处理量 | 仍随引擎池事件量增长，不因 R 增大而下降 |
| 每个 router 的索引内存 | 仍需容纳自己管理的全量缓存元数据 |
| 请求处理能力 | 可通过增加 router 副本扩展，但仍受其他环节限制 |

例如 4 个 router、100 个引擎、每引擎 2 个 rank，同时订阅 KV 与 Load 两类流，连接数量级约为：

```text
4 × 100 × 2 × 2 = 1,600
```

这是示意值，实际取决于发布 rank 和功能开关。

所以：**加 router 可以分摊请求处理，不能自动分摊每份完整索引的事件摄入成本。**

### 12.3 Router 不是完全无状态

它有缓存视图、负载表、熔断器、session binding 和本地计数等进程状态。更准确的描述是：

> 请求面可多副本部署，部分状态可从外部信息重建，但状态并不自动全局共享。

不同副本的熔断状态、in-flight 计数和事件进度可以不同。没有跨副本共识协议保证它们在每个时刻做出相同决定；即使看见同一负载，P2C 的随机性也可能产生不同选择。

### 12.4 新副本如何避免缓存盲区

新 router 从 ZMQ 实时流中途加入，看不到加入前已存在的全部缓存。仅收到后续增量，无法自动重建完整历史。

已有 **peer snapshot bootstrap**：

```text
发现热 router 同伴（--kv-peer-selector）
  → 先启动自己的实时订阅，并暂存相关增量
  → 从同伴经 HTTP 获取缓存快照与每 rank 的 cursor
  → 校验快照与本地增量能否连续衔接
  → 应用快照，去重并接续后续事件
```

Cursor 不只是去重：还要证明增量没有在快照后缺一段。否则漏掉 `BlockRemoved` 就可能长期误判某处有缓存。

有超时、是否要求 seed 等配置。它解决的是启动/重建视图，不是把长期事件处理分摊给其他 router；若所有副本都没有历史快照，也不能凭空恢复引擎完整缓存。

### 12.5 事件缺口怎么办

当前本地 subscriber 已有 sequence repair：

- 检测序列回退，以识别 publisher 重启等情况。
- 检测向前的 gap。
- 当 worker 公布 replay 端点时，向其获取缺失增量并保持按序交付。

这比裸 PUB/SUB 更可靠，但仍受 replay 可用性、历史保留等条件约束。**Peer 快照和事件重放是两件互补的事**，也都不等于持久化共识日志。

LoadStat 是周期性 gauge，新快照可覆盖旧快照，恢复需求不同于必须正确应用增删的 KV event。

### 12.6 外部 indexer 如何解耦

另一条路径是独立的 `sgl-kv-indexer`：

```text
引擎 KV PUB → 每流 bridge → indexer server
                              ↑
                        router 按请求查询
```

它将 KV 事件消费和缓存位置索引从 router 请求面抽离，减少 router 副本增加造成的 KV 事件重复消费。

但要注意两点：

1. **不代表所有订阅都消失**：外部模式下本地 KV 树不维护，但 router 仍可订阅引擎 LoadStat，并读取哈希所需元信息。
2. **当前 indexer 不是成熟分布式索引服务**：该构建明确为实验性单进程内存索引，要求部署一个 server；无持久化、复制或 server 间状态共享，也没有完整的序列门控、重放恢复、worker liveness TTL。

因此不能把“可抽离为 indexer”写成“当前已经具备可任意分片、自动高可用的索引层”。重启丢状态、bridge 断连丢事件、worker 死亡后的旧记录等都需要认真评估。

Router 查询默认有 100ms deadline 和 32 并发上限。普通连接失败、超时等可降级为无前缀信号；在本文的 reorg cache-aware 路径中随后走负载备选。协议拒绝类错误不属于同一种降级。

源码：[index.rs](src/state/kv_events/index.rs)、[subscriber.rs](src/state/kv_events/subscriber.rs)、[bootstrap.rs](src/state/kv_events/bootstrap.rs)、[sgl-kv-indexer/README.md](sgl-kv-indexer/README.md)。

## 13. 实践调优与关键边界

以下是基于机制的工程建议，不是源码规定或已测得的最佳参数。

### 13.1 阈值应按 use case、bucket 和角色校准

| 场景 | 优先观察 | 调优重点 |
| --- | --- | --- |
| 交互聊天 | TTFT P95/P99、排队时间 | 控制排队工作量，评估热点是否需要 balanced |
| 长上下文 | prefill token 积压、KV 压力 | 按 token 工作量设门槛，预留单个大请求余量 |
| 离线批处理 | 完成吞吐、积压增长、资源利用率 | 可接受更深队列，但仍要防无限积压 |
| 高共享前缀 | 命中率、热点引擎排队、重复 prefill | 联调 affinity 门槛与 admission |
| P/D 分离 | prefill 的 TTFT、decode 的 TPOT 与 KV | 分角色设策略与限制 |

高 KV 占用并不自动意味着危险：可回收缓存与不可回收活跃状态不同。不要因为看到缓存“接近满”就不加分析地拒绝请求。

### 13.2 建议的校准流程

1. 固定模型、硬件、请求输入/输出长度分布与 SLO，先建立基线。
2. 逐步增加流量，找到排队、TTFT、TPOT 或抢占开始明显恶化的区间。
3. 选与瓶颈对应的 admission 指标，而非同时随意设置五个阈值。
4. 对 prefer/balanced 做同流量对比，看延迟、吞吐、命中与各引擎负载分布。
5. 观察超限原因、spillover 和 503，区分阈值过严与真实容量不足。
6. 在多 router 数量下复测，本地 in-flight 限制和事件开销会随拓扑改变。

可用“允许排队时间 × 实测有效 prefill 吞吐”粗估 token 队列门槛，但必须留出请求自身计算、网络、调度等时间预算，不能把整个 TTFT SLO 都当成排队预算。

### 13.3 四个容易混淆的边界

**Admission 与网关限流不同，但 admission 本身就是引擎级准入控制。** 上游租户配额、全局 QPS、排队与负载丢弃仍需独立设计。

**KV 门槛不是 OOM 保证。** 它观察的是上报统计，既非严格内存预留，也非 GPU 显存硬限制。

**Balanced 不是自动选择全局最快引擎。** 它只比较 A 与抽样得到的 B，而且默认比较 token 工作量代理。

**Peer bootstrap 不是横向分片。** 它改善新副本的缓存视图完整性，不降低每个副本的稳态全量索引负担。

## 14. 源码阅读索引与讨论勘误

### 14.1 阅读顺序

| 主题 | 入口 |
| --- | --- |
| 官方架构与配置例子 | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Kubernetes 发现 | [discovery/k8s.rs](src/discovery/k8s.rs) |
| 引擎注册与协调 | [workers/manager.rs](src/workers/manager.rs) |
| 候选健康过滤 | [workers/registry.rs](src/workers/registry.rs) |
| 熔断状态机 | [health/circuit_breaker.rs](src/health/circuit_breaker.rs) |
| 请求结果如何影响熔断 | [proxy/mod.rs](src/proxy/mod.rs) |
| 负载接收与新鲜度 | [engine_reported_load.rs](src/state/load_monitor/engine_reported_load.rs) |
| 长短分桶 | [buckets_reorg.rs](src/buckets_reorg.rs) |
| Admission | [policies_reorg/admission.rs](src/policies_reorg/admission.rs) |
| Cache 候选与 A/B 构建 | [policies_reorg/cache_aware.rs](src/policies_reorg/cache_aware.rs) |
| Balanced 切换公式 | [policies_reorg/affinity.rs](src/policies_reorg/affinity.rs) |
| P2C 与负载字典序 | [power_of_two.rs](src/policies_reorg/power_of_two.rs)、[engine_ranking.rs](src/state/load_monitor/engine_ranking.rs) |
| 本地树与 prefix provider | [tree.rs](src/state/kv_events/tree.rs)、[prefix_provider.rs](src/state/kv_events/prefix_provider.rs) |
| 事件订阅与恢复 | [subscriber.rs](src/state/kv_events/subscriber.rs)、[bootstrap.rs](src/state/kv_events/bootstrap.rs) |
| 独立索引服务的实际限制 | [sgl-kv-indexer/README.md](sgl-kv-indexer/README.md) |

### 14.2 对此前口头讨论的修正

| 此前过于简化的说法 | 更准确的理解 |
| --- | --- |
| Prefer 完全不按负载排序 | 命中量同分时仍可用负载打破平局；没有 A 时也会走随机 P2C |
| 候选逐个检查，遇到 A 立即停止所有检查 | 语义上取第一个通过者；当前实现会先检查这批 cache 候选，再取首个通过者 |
| B 只来自非 cache 候选 | B 排除 A 和被拒候选，其他通过的 cache 候选也能参与 |
| 有命中但都没进 top-K，所以没有 A | 合法配置且非空命中集合下 top-K 会保留候选；没有 A 更常见于门槛过滤或准入失败 |
| KV usage 就是已用显存比例 | Admission 用的 token 口径还含排队统计，不等于 GPU 显存比例 |
| 上报延迟为 1～5 秒 | 1 秒是未变化统计的心跳间隔，5 秒是 router 过期窗口，不是固定传输延迟 |
| Router 完全无状态，副本互不通信 | 有本地软状态；peer bootstrap 会通过 HTTP 获取同伴快照 |
| 接收相同事件就必然有完全相同视图 | 还取决于加入时间、丢失/重放、处理进度和本地辅助状态 |
| KV 事件只有 PUB/SUB，没有修复 | 本地 subscriber 已支持在可用时向 replay 端点修复序列缺口 |
| 不满 block 的尾部必定忽略 | Hash 算法支持短尾块；能否命中取决于实际哈希和索引状态 |
| 本地前缀信号只来自引擎 event | 确认树依赖 event，provider 还有 pending/media placement 等辅助信号 |
| 外部 indexer 解决了完整的 HA 与分片 | 当前构建是实验性单进程内存索引，无复制与完整恢复保证 |

最终可以用一句话串起全篇：

> **发现层找到引擎，熔断层隔离访问故障，bucket 划分工作负载，admission 排除超限引擎，cache-aware 在缓存首选 A 与负载备选 B 之间取舍；而事件索引的复制、恢复与成本，决定了 router 横向扩展的实际边界。**
