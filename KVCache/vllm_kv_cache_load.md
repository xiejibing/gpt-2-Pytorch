# KV Cache Offloading：调度、ModelRunner 与异步加载走读

本文基于仓库 commit `418af60730`，整理 V1 Scheduler 经
`OffloadingConnector` 接入 `TieringOffloadingManager` 的调度链路。
覆盖 lookup、请求推迟与重试、GPU block 分配、connector metadata 构建，
以及 Executor/Worker 通信、ModelRunner 输入准备和 KV 加载完成后的恢复。
第16至22节补充最近的 ModelRunner、同步预算、异步加载、
secondary 选择及命中归因与例子，
同样按上述 commit 的源码核对；导航优先使用函数名，而非固定行号。

本文不将该实现泛化到 LMCache、NIXLConnector 或 simple offloading；
不同 connector 可以采用不同的缓存组织和传输机制。

## 1. 整体链路与职责

```text
请求进入 Scheduler
  |
  +-- connector.on_new_request：建立请求级 offloading 状态
  |
Scheduler.schedule()
  +-- GPU 本地 prefix-cache lookup
  +-- connector.get_num_new_matched_tokens
  |     +-- 生成 offload_keys
  |     +-- _lookup：计算所有相关 group 可共同复用的边界
  |           +-- CPU primary lookup
  |           +-- secondary lookup / promotion
  |
  +-- 结果未确定：skip，调度结束时重新入队
  |
  +-- 结果确定：
  |     +-- allocate_slots：接纳本地块，分配加载及计算所需 GPU 块
  |     +-- update_state_after_alloc：pin CPU 源，创建 load job
  |
  +-- build_connector_meta
        +-- 同步请求的 group_states
        +-- 标记传输安全屏障 jobs_to_flush
        +-- 创建 store jobs
        +-- 打包 metadata
        +-- 处理结束请求、重置本步记录
        +-- on_schedule_end：提交 promotion、flush lookup 批次
  |
Worker：根据 metadata 提交 GPU <-> CPU 传输
  |
完成结果回到 Scheduler：更新任务与引用，恢复等待加载的请求
```

| 组件 | 主要职责 |
|---|---|
| Scheduler | 决定请求是否执行、计算多少 token、分配 GPU KV 资源 |
| OffloadingConnector | Scheduler/Worker 接口适配，计算可加载长度约束 |
| OffloadingConnectorScheduler | 请求状态、跨 group lookup、load/store 任务及 metadata |
| TieringOffloadingManager | CPU primary 与 secondary 的查询、promotion、生命周期 |
| CPUOffloadingManager | key 到 CPU 槽位的映射、引用与淘汰 |
| Secondary tier | 文件、对象存储或 peer 的查询与 CPU 数据传输 |
| OffloadingConnectorWorker | 将 load/store spec 转成设备地址，提交和收集传输 |

## 2. 数据结构：内容身份、物理位置与请求视图

### 2.1 Block hash 与 OffloadKey

`Request.block_hashes` 按 `tokens_per_hash` 粒度增量计算链式哈希：

```text
h[i] = hash(parent_hash, 本段 token IDs, extra_keys)
```

`extra_keys` 区分相关的 LoRA、多模态、cache salt 等条件；
启用 hash lookahead 时，还会包含所需的后续 token 信息。
链式 hash 指纹覆盖该边界之前的前缀，而不只当前段。
缓存系统依赖哈希算法的碰撞安全性，并非再逐 token 比较。

`RequestOffloadState.update_offload_keys()` 按 group 抽取 chunk 末尾的哈希：

```python
stride = group_config.hashes_per_chunk
start = stride * (len(group_state.offload_keys) + 1) - 1
for block_hash in request.block_hashes[start::stride]:
    key = make_offload_key(block_hash, group_config.group_idx)
```

```text
OffloadKey = block_hash + group_idx 的 4 字节编码
```

例如 `tokens_per_hash=16`、`tokens_per_chunk=64`，每个 chunk 取一个 key：

```text
block_hashes：h0 h1 h2 h3 | h4 h5 h6 h7
chunk keys：          h3+group       h7+group
```

普通完整 chunk key 对应一个 offload chunk，不是 GPU 物理 block ID。
Partial-tail 路径还会为更细的边界注册 key。
默认 `blocks_per_chunk=1`，chunk token 数取决于对应 group 的有效 block 大小，
不能把所有模型、group 的 chunk 都视为固定 token 数。

### 2.2 三种“表”不是同一张表

| 结构 | 映射 | 用途 |
|---|---|---|
| GPU prefix-cache 索引 | 内容 hash/group 到 GPU 缓存块 | 查本地复用 |
| CPU cache policy | `OffloadKey -> ChunkStatus` | 查外部缓存的 CPU 槽位 |
| 请求 block table | 逻辑块位置到 GPU 物理 block ID | attention 定位及传输目标映射 |

CPU 的 `ChunkStatus` 保存 `chunk_id` 和 `ref_cnt`：

```text
ref_cnt = -1：写入未完成
ref_cnt =  0：可读、可淘汰
ref_cnt >  0：可读、被传输引用，不可淘汰
```

Tiered primary 的实际数据位于共享 mmap 的固定槽位中，
对 secondary 暴露为 `(num_chunks, row_stride_bytes)` 的零拷贝 memoryview。
`chunk_id` 是其中的行号，不从 hash 推导；key 与槽位的关联在 store/promotion
分配时登记。淘汰后同一个 key 可能被分配到其他槽位。

### 2.3 请求的 group_states

请求进入 connector 时，`on_new_request()` 创建 `RequestOffloadState`，
其 `__post_init__()` 为各 offload group 创建状态：

| 字段 | 写入时机 |
|---|---|
| `offload_keys` | lookup 前，以及后续 metadata 构建时增量补齐 |
| `lookup_hit_end_chunk_idx` | 完整 chunk lookup 时记录 full-attention 查找边界 |
| `num_hit_chunks` | lookup 后，按本地加外部命中长度更新 |
| `block_ids` | `_update_req_states()` 从 SchedulerOutput 同步 GPU 块映射 |

`offload_keys` 是查询输入，不是查找结果。
`update_state_after_alloc()` 创建 load 时直接读取传入的 `KVCacheBlocks`，
并不依赖尚未同步的 `group_state.block_ids`。

## 3. Scheduler 发起 lookup

Scheduler 先查 GPU 本地 prefix cache，再询问 connector 可额外复用多少 token。

### 3.1 本地部分块与外部查询起点

```python
partial_tail = num_new_local_computed_tokens % self.block_size
block_aligned_local = num_new_local_computed_tokens - partial_tail
ext_tokens, load_kv_async = connector.get_num_new_matched_tokens(
    request, block_aligned_local
)
```

外部返回值是相对于这个对齐起点的增量，不一定相对于完整本地命中长度。
例如 block=16、本地命中38，则起点为32、partial tail为6：

```text
本地：[0,38)
外部返回16：提供 [32,48)
```

若 `ext_tokens > partial_tail`，外部边界确实更深：
Scheduler 截断本地 lookup 结果到32，使用本地32加外部16，总复用48。
这避免采用本地共享部分块后，其 CoW 与外部加载发生冲突。
截断只修改 lookup 结果视图，不删除缓存、不修改原块或引用计数。
若外部未超过本地尾部，则保留本地命中，不做无收益的外部加载。

### 3.2 Connector 接口返回值

```text
(0, False)       无新增可用外部 KV；剩余部分正常计算
(N, False)       N 个外部 token 采用本步 sync load
(N, True)        N 个外部 token 采用跨 step async load
(None, False)    暂时无法确定或安全采用命中结果；推迟请求
```

`None` 不等于 MISS，也不等于 GPU block 不够。
后者是 `allocate_slots()` 返回 `None`，属于不同阶段。

### 3.3 get_num_new_matched_tokens 内部

主要顺序：

1. 取得本步 manager 访问锁，清理请求旧 block 映射等重启记录。
2. 若请求还有未完成的 `transfer_jobs`，直接返回 `(None, False)`。
3. 补齐 `offload_keys`，记录 `num_locally_computed_tokens`。
4. 若禁用外部读取、此前 load 失败、offloading 未就绪或只写模式，
   则本次新增命中设为0；否则调用 `_lookup()`。
5. 更新 lookup 延迟统计及 `num_hit_chunks`。
6. 根据 `sync_load_budget_bytes` 等条件选择 sync/async load。

### 3.4 max_num_new_tokens

这是“本地命中之后最多再加载多少 token”的上限，不是本步计算预算。
Connector 的 `_max_loadable_tokens()` 根据未被它 offload 的 group 的本地命中边界
自动计算该上限，避免只补齐部分 group 却跳过其他 group 所需的计算。
没有此类约束时返回 `None`。

请求级 `max_load_tokens` 是另一项限制；两者都限制 lookup 的候选终点。

## 4. _lookup：跨 group 求可复用边界

```text
_lookup()
  +-- _lookup_complete_chunks()
  +-- _lookup_partial_tail_hit()
  +-- 必要时更新 shared_prefix_boundary
```

### 4.1 完整 chunk lookup

先根据请求长度、加载上限、group chunk/hash 数量及所需对齐确定候选边界。
涉及稀疏 group 时，还要考虑最后 token 重算与 Mamba 对齐。

随后按 `_lookup_groups` 查询。这里并非只有两种模型，而是两类查找策略：

| group | 查找策略 |
|---|---|
| Full attention | 前向扫描连续 chunk 前缀 |
| Sliding window | 从后往前找满足窗口的连续命中 |
| Chunked local attention | 按所需局部窗口处理 |
| Mamba/recurrent group | 映射为窗口大小1，寻找对应边界的状态快照 |

该分类依赖实际 cache manager 配置，不能把所有名为 Linear Attention 的模型
都无条件视为同一种缓存实现。

### 4.2 _maximal_prefix_lookup

逐 key 调用 `manager.lookup()`：

| 返回 | 行为 |
|---|---|
| `HIT` | 命中计数加1 |
| `HIT_PENDING` | 计数加1，但标记需要推迟 |
| `RETRY` | 标记需要推迟，继续扫描，触发后续 key 探测 |
| `MISS` | 停止扫描 |

最终返回连续命中 chunk 数，或者因 pending 返回 `None`。
不是拿 key 去 GPU block table 匹配，而是查 CPU/secondary 的 key 索引。

链式 hash 确保身份包含前缀，但不保证前缀所有 chunk 仍驻留：
前面某 chunk 可能已淘汰，后面仍存在。Full attention 需要完整的历史 KV，
因此从查询起点遇到缺口后不能直接采用后面孤立的命中。

### 4.3 Sliding-window / Mamba 与收敛

窗口查找允许窗口之前的 chunk 不存在，但所选边界对应的必要窗口/状态必须可用。
不同 group 可能收紧共同边界；边界改变后，先前查过的窗口位置可能不再适用，
或此前 pending 的 key 已不在所需范围内。因此算法按需重新遍历，
直到得到所有相关 group 都支持的边界。

`full_attention_hit_boundary` 保留被稀疏 group 收窄前的 full-attention 边界，
用于 partial tail 和共享前缀衔接状态处理。

### 4.4 Partial-tail lookup

支持 partial tail 时，在完整 chunk 结果之后尝试更细、按 hash 粒度对齐的边界。
对候选边界，所有所需 group 的 boundary key 及必要的 bridge chunk 都必须可读。

完整结果本来是 `None` 时不继续扩展。
没有可用 tail 但仍 pending 时，完整命中为0则返回 `None`；
已有可用完整命中时可以回退使用它，不必为额外 tail 一直等待。

### 4.5 lookup 返回 None 的主要来源

| 来源 | 含义 |
|---|---|
| 请求已有 transfer jobs | 当前不允许再次发起该请求的 load |
| 所需 key 为 `RETRY` / `HIT_PENDING` | 探测、写入或 promotion 尚未就绪 |
| 命中范围涉及 `_chunks_being_loaded` | 同一 key 的先前 GPU load 未完成，需推迟 |
| partial tail pending 且无完整命中可退回 | 尚不能确定可用结果 |

多 group 收敛可能排除不再需要的 pending key，所以不能简单理解成
“扫描中任何一个 pending 都永久决定最终返回 None”。

## 5. Tiering lookup：优先级与异步机制

### 5.1 CPU primary 优先

`TieringOffloadingManager.lookup()` 先处理已完成的后台任务，再查 primary：

```text
CPU HIT         -> 立即返回 HIT
CPU HIT_PENDING -> 立即返回 HIT_PENDING
CPU MISS        -> 按配置顺序查询允许读取的 secondary tiers
```

Secondary 返回 `RETRY` 时仍继续查后面的 tier；后面若已 HIT，
可以直接选它发起 promotion，不必等待前面 tier 的答案。
因此优先级是遍历顺序优先，不是严格等待高优先级 tier 先完成。

Secondary 命中后先为 CPU 槽位占位并排队 promotion，返回 `HIT_PENDING`。
Primary 无法为 promotion 分配槽位时可以返回 MISS，而非无限重试。
该 tiering 实现从 CPU primary 向 GPU load，不直接从 secondary load 到 GPU。

### 5.2 FS：同步文件检查的后台线程化

`FsAsyncLookupManager.batch_lookup()` 本身执行同步文件存在性检查，
异步性来自基类 `AsyncLookupManager`：

```text
scheduler 线程：
  lookup(new key)
    -> _lookup_state[key] = LookupState(result=None, phase=PENDING)
    -> 追加 _lookup_batch
    -> 返回 None，FS 映射为 RETRY

调度结束：
  flush()
    -> 非阻塞 drain 已完成结果
    -> 新批次 phase=PENDING -> IN_FLIGHT
    -> 批次送入 _lookup_queue

lookup 后台线程：
  取批次，按 request 分组
    -> batch_lookup()
    -> 将结果送入 _pending_results

后续 lookup：
  drain_results()
    -> 将已有结果写回 _lookup_state
    -> phase=RESOLVED，result=True/False
```

`_lookup_state` 是 dict，不是队列。重复 key 查询复用已有状态，不重复提交。
后台线程不直接修改 scheduler 维护的 `state.result`。
结果未完成或尚未 drain 时，scheduler 看到的仍是 `None`。
Generation 用于忽略过期结果。

首次登记、提交、拿到结果不保证只跨一个 step；真正的文件存在性结果为 True 后，
仍需等待 FS -> CPU promotion，才能获得 primary HIT。

### 5.3 P2P：控制消息查询

Symmetric-P2P 根据请求的 source 指定 peer：

```text
register_lookup(kv_request_id, key)
  -> probes[key]=None，记录 unsent
on_schedule_end()
  -> 批量 LookupMsg
peer：
  -> serve_external_requests()
  -> 查询 peer 的 tiering manager，排除接收查询的 P2P tier
  -> HIT 时 pin CPU chunk；pending 则后续重试
  -> 所有 key 确定或超时后回复 LookupRespMsg
本端 session.poll()
  -> on_lookup_resp() 写回 probes[key]=True/False
```

查询与回复走 ZMQ/TCP 控制面；KV 实际搬运走 NIXL 数据面，
是否采用 RDMA 取决于 backend、硬件和配置。
P2P 不使用 FS 的 `AsyncLookupManager`；manager 的 tier-poll 线程也可推进会话，
包括对端空闲时服务查询。Session 未就绪时当前 lookup 会回退 MISS。

PD 的非 probe 模式不同：通常先返回 HIT，再由 fetch 路径处理，
不能将 symmetric-P2P 的探测流程套用到所有 P2P 请求。

## 6. Lookup pending：如何跨 step 重试

Scheduler 收到 `ext_tokens is None`：

```python
skip_request(request_queue)
continue
```

`skip_request()` 暂时移出当前队列，将请求记入 `deferred_waiting`，
并放入本步 skipped 容器。扫描结束后，重新放回对应实际等待队列。

| 结构 | 含义 |
|---|---|
| `waiting` 等 RequestQueue | 真正按策略取请求的队列 |
| `step_skipped_*` | 防止当前扫描反复处理同一请求的临时容器 |
| `deferred_waiting` | 标记被推迟/阻塞的请求的 set，用于记账、统计等 |

`deferred_waiting` 不是 waiting queue。请求重新入队后可以同时存在于两者；
后续调度仍从实际队列取请求，成功进入 running 时移除 deferred 标记。

Lookup pending 的请求本步不执行 forward，但其探测/promotion 可以继续推进。
之后某步再次轮到它时读取已有 lookup 状态；没有结果就再次 skip。
不是后台线程直接唤醒请求，也不保证紧接着下一步必然查到或执行。

Lookup pending 本身不设置 `WAITING_FOR_REMOTE_KVS`；
该状态用于已确定命中、已安排 GPU 目标块的异步 CPU -> GPU 加载。

## 7. 命中确定：GPU 空间与 load job

### 7.1 allocate_slots

它安排请求的 GPU KV 存储，不计算 KV，也不搬运 CPU 数据：

```text
本地已命中块     -> 接纳并增加引用
外部命中的 token -> 分配目标 GPU 块
新计算/lookahead -> 补齐可写空间
```

所需空间不足返回 `None`，由 Scheduler 处理。
新物理块来自 `BlockPool.free_block_queue` 队首，
无需连续物理 ID；本地命中则直接采用 hash 查到的已有块。
KV 大池在启动时建立，这里主要分配 ID、引用和请求映射。
Hybrid/sparse group 可保留 null 占位，不为整个历史前缀分配实块。

### 7.2 update_state_after_alloc

拿到实际 GPU blocks 后：

1. 根据命中边界和各 group 的保留窗口确定要加载的 keys。
2. `manager.prepare_load(keys)` 查询 CPU policy，取得 `chunk_id`，
   增加引用、禁止淘汰；tiering manager 委托 primary 执行。
3. 构造 `CPULoadStoreSpec` 和 `GPULoadStoreSpec`。
4. 创建 `TransferJob`，登记 `_current_batch_load_jobs`、
   请求的 `transfer_jobs` 及等待各 worker 完成的计数。

```text
OffloadKey -> CPU ChunkStatus.chunk_id
                            |
load job：CPU 源槽位 IDs -> GPU 目标块 IDs
```

`prepare_load()` 不分配新的 CPU 源槽位，也不提交 DMA。
Lookup 与 pin 处于本步 manager 锁保护区内，避免中途被 store/promotion 淘汰。

## 8. _build_connector_meta：调度收尾与任务下发

执行位置是 `Scheduler.schedule()` 尾部，不是 GPU forward 完成后。
外层 `build_connector_meta()` 保证取得本步访问锁，并在 finally 中释放。

### 8.1 按执行顺序

| 顺序 | 工作 | 目的 |
|---|---|---|
| 1 | `_update_req_states()` | 根据 SchedulerOutput 同步 keys、完整/增量 GPU block 映射等 |
| 2 | 处理抢占请求的旧 transfer jobs | 标记必须 flush 的任务，不把本步尚未下发的新 load 当旧任务 |
| 3 | 检查新分配块与 pending jobs 的交集 | 防止旧传输所需 GPU 数据被覆盖 |
| 4 | store handlers 构建 store jobs | 按各 trigger 和进度选择可保存数据、准备 CPU 槽位及任务 |
| 5 | 构造 `OffloadingConnectorMetadata` | 打包下发给 Worker 的传输指令 |
| 6 | 通知结束请求 | 所有结束请求的 prepare_store 发出后，通知 manager；有在途任务则延迟清理 |
| 7 | 重置本步临时状态 | 清空 load 集合、sync 预算计数、flush 集合、新分配块记录 |
| 8 | `manager.on_schedule_end()` | 收尾后台工作、提交积累的 promotion/cascade、flush tier 查询 |

Store 生成依据 handler 的具体触发条件，不能简单视为
“本步刚计算的所有 KV 都立即被保存”。
Load jobs 主要在前面的 `update_state_after_alloc()` 创建，这里负责打包。

### 8.2 Metadata 内容

```python
OffloadingConnectorMetadata(
    load_jobs=...,
    store_jobs=...,
    jobs_to_flush=...,
    offloading_enabled=...,
)
```

本步变量重置采用替换集合/字典，已构造的 metadata 仍持有待下发任务，
不会因为随后重置而丢失。

### 8.3 两种 flush 不同

| 名称 | 含义 | 是否等待 |
|---|---|---|
| `AsyncLookupManager.flush()` | 将本步新 key 批次送给 lookup 后台线程 | 不等待探测 |
| `jobs_to_flush` | Worker 使用旧 GPU 块被覆盖前完成相关任务的安全屏障 | Worker 会提交相关 store 并等待指定任务 |

Tiering 的 `on_schedule_end()` 先处理完成任务、服务 peer，
再提交积累的 promotion/cascade，最后调用各 tier 的 `on_schedule_end()`。
FS 在该 hook 中 flush lookup，P2P 在该 hook 中发送积累的 LookupMsg。
即使本步没有安排 forward，metadata 构建和这些后台推进仍可以执行。

## 9. Worker 侧执行与完成汇合

### 9.1 Sync / async CPU -> GPU load

当前 Worker hook 位于 `v1/worker/gpu/kv_connector.py`：

| 路径 | 提交时机 | 该请求何时计算 |
|---|---|---|
| Sync load | `pre_forward()` 提交 expedited load，并等待完成 | 本步 forward |
| Async load | 无 sync load 的批次在 `post_forward()` 提交 | 数据完成、请求恢复后 |

`has_sync_kv_loads` 是批次级标记；一个批次同时包含 sync 和 async jobs 时，
统一的 `start_kv_transfers()` 会在 pre-forward 提交这些 jobs，
但只等待 sync jobs，不能理解成每个 async job 都一定 post-forward 提交。

Async 请求设置 `num_new_tokens=0`、`WAITING_FOR_REMOTE_KVS`，
不参加本步 forward。没有模型计算时，`no_forward()` 仍执行传输 hooks。
Sync/async 是调度是否等待的区别；底层 submit_load 都提交异步传输，
sync 路径额外等待完成 event，不只是与计算共用一个 stream 保序。

### 9.2 Store 与完成回传

普通 store 在本步 `prepare_store_kv()` 登记后延迟提交，
通常由下一步的 preemption handling / transfer-start 路径发起。
安全屏障要求时会提前提交并等待，避免旧块被覆盖。

Worker 回传 `kv_connector_worker_meta.completed_jobs`：

```text
OffloadingConnectorScheduler.update_connector_output()
  -> 汇总各 worker ack
  -> pending_count 归零
  -> load：complete_load，释放 CPU 引用
  -> store：complete_store，发布成功写入或处理失败
  -> 清理请求 transfer_jobs 等任务记录
```

Async load 另回传 `finished_recving`。Base Scheduler 记录完成请求，
后续 `_handle_blocked_waiting_request()` 调用 `_update_waiting_for_remote_kv()`，
登记已加载的 GPU prefix-cache 块并恢复请求。
完整 prompt 命中通常仍需重算最后 token；特定模型还会按 replay 规则处理。
失败路径会调整有效前缀、回退计算；当前请求 load 失败后不再重复读取 offload cache。

## 10. 一次 FS 命中的跨 step 示例

```text
Step N：
  GPU 本地命中32
  FS key 尚未探测 -> lookup 返回 None
  请求本步不计算，重新入队
  build_connector_meta -> on_schedule_end -> flush 查询

后台：
  文件检查完成，结果进入 pending_results

之后 Step M：
  drain -> FS 确认 HIT
  在 CPU 占位、积累 promotion -> HIT_PENDING
  请求仍推迟
  build_connector_meta -> 提交 FS -> CPU promotion

之后 Step K：
  promotion 完成，primary HIT，外部命中16
  allocate_slots -> GPU 目标块
  prepare_load -> pin CPU chunk，创建 load job
  build_connector_meta -> 打包 load，生成其他需要的 store 等任务

Worker：
  sync：本步先加载、等待，再 forward
  async：请求不 forward，提交传输，之后回传完成并恢复
```

这里的 M、K 不是固定的 N+1、N+2；由 I/O 延迟和实际调度机会决定。
这条实现有“首次访问后后台探测/promotion”，但不能等同于
“扫描整个 waiting queue、请求一入队就预取”。

## 11. Secondary lookup 多个 step 未完成时

Scheduler/OffloadingConnector 没有统一的“等待 N 个 step 后放弃”机制。
只要结果仍为 `None`，请求继续被 skip、重新入队、在之后的调度机会重试。
`deferred_lookup_start_time` 仅用于延迟统计，不是 timeout deadline。

| 实现 | 长时间没有结果时的处理 |
|---|---|
| FS/Obj 的 `AsyncLookupManager` | 框架没有 lookup deadline；后台调用未返回时结果一直为 `None` |
| 后台 `batch_lookup()` 抛异常 | 记录 warning，本批结果按 False/MISS 返回 |
| P2P server | 当前 pending 查询期限为5秒，剩余 pending keys 转 MISS 并回复 |
| P2P client | 当前无查询响应进展期限为8秒，超时日志后断开 peer session |

FS 的同步文件检查若长期阻塞而不抛异常，相关请求可能持续等待。
每个 lookup manager 的后台线程串行处理批次，也会拖住后面的探测。
Obj 底层库是否另外提供超时，不属于 `AsyncLookupManager` 的保证。

P2P timeout 按 monotonic 实际时间计，不按 scheduler step 数计；
检查由 poll/serve 路径驱动，并非精确到点的定时中断。
Client 发送查询后建立 deadline，收到新的解析进展时可以延长它。
Session 断开后，相关 source/session 状态使后续 lookup 回退 MISS。

回退 MISS 不一定意味着整个 prompt 都重算：仍可保留有效的本地和已确认外部前缀，
只计算不能复用的部分。另一个 secondary 已 HIT 时，也可能提前选用它。

## 12. Schedule 返回后：SchedulerOutput 如何到 Worker

### 12.1 进程与队列拓扑

以 `MultiprocExecutor` 为例：

```text
EngineCore 进程                           GPU Worker 进程
  Scheduler
    -> SchedulerOutput
  Executor（也在 EngineCore 进程内）
    -> rpc_broadcast_mq.enqueue --------> dequeue
                                          -> WorkerWrapper
                                          -> GPU Worker
                                          -> ModelRunner
    <- response_mq.dequeue <------------ worker_response_mq.enqueue
    -> Future 返回结果
  Scheduler.update_from_output
```

Executor 不是额外的中转进程，而是 EngineCore 内部的分发与收取组件。
RPC 广播面向该 Executor 管理的 ranks，不表示一个请求广播给所有 DP 副本。
单进程 Executor 则直接调用 driver worker，不经过上述跨进程广播。

### 12.2 EngineCore 提交执行

`EngineCore.step()`：

```python
scheduler_output = self.scheduler.schedule(...)
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
outputs = self.scheduler.update_from_output(scheduler_output, model_output)
```

SchedulerOutput 包含请求更新、本步 token 数、GPU block 映射、
connector metadata 等，不携带需要搬运的 CPU KV 内容。
`execute_model()` 返回 None 在正常生成路径上可以表示需要另调 `sample_tokens()`，
不能简单当成“这一步没有模型执行”。

### 12.3 collective_rpc 的消息

`MultiprocExecutor.execute_model()`：

```python
self.collective_rpc(
    "execute_model",
    args=(scheduler_output,),
    non_block=non_block,
    ...
)
```

随后消息入队：

```text
("execute_model", (scheduler_output,), kwargs, output_rank)
```

消息同时携带方法名和参数。不是先通知 Worker 再让它向 EngineCore 拉取
SchedulerOutput；普通路径中消息已经带上 SchedulerOutput。
`output_rank` 决定需要回传结果的 rank；启用 connector aggregators 时，
可以收集多个 rank 的结果再汇总。

### 12.4 Worker 何时 dequeue

Worker 启动后常驻：

```python
while True:
    rpc_request = self.rpc_broadcast_mq.dequeue(indefinite=True)
    self._execute_worker_rpc(rpc_request)
```

空闲时 Worker 正在 dequeue 等消息；消息可读就取出。
如果正在处理前一个 RPC，新消息留在队列里，前一个 RPC 返回后再取。
同一 Worker 的 RPC host 调用在这个循环内串行执行，
但 RPC 返回不等于所有 GPU kernel 都完成，CUDA stream/event 管理实际依赖和重叠。

取出消息后按方法名分发：

```text
getattr(worker_wrapper, method)(*args, **kwargs)
  -> WorkerWrapperBase.execute_model()
  -> GPU Worker.execute_model()
  -> model_runner.execute_model()
```

Wrapper 处理多模态缓存等适配；GPU Worker 负责 PP 中间张量收发等环境逻辑；
ModelRunner 更新请求状态、构建输入、attention metadata，执行 forward 和输出处理。
KV load 的 pre/post-forward hooks 见第9节。

## 13. rpc_broadcast_mq：共享内存如何通信

它是 `shm_broadcast.MessageQueue`，不是纯共享内存实现：

| reader/消息类型 | 主要传输路径 |
|---|---|
| 本机、消息能放入槽位 | 共享内存 ring buffer；ZMQ 辅助通知 |
| 本机、超过槽位容量 | 槽位放 overflow 标记，实际消息经 ZMQ IPC |
| 远端 reader | ZMQ TCP，不能映射本机共享内存 |

### 13.1 建立映射

Executor 创建命名 `multiprocessing.shared_memory.SharedMemory`，
通过 handle 将共享内存名字、尺寸、reader 编号及 socket 信息提供给 Worker。
Worker 按名字打开该区域，各进程访问同一份底层内存，
不要求映射到相同虚拟地址。

共享的是字节，不是跨进程可直接使用的 Python 对象指针：
消息通常经 pickle 编码，reader 解码后得到自己进程内的对象。

### 13.2 Ring buffer 和发布协议

```text
数据区：  [slot 0][slot 1]...[slot M-1]
元数据：  [meta 0][meta 1]...[meta M-1]

每个 meta：
  written_flag | reader0_flag | reader1_flag | ...
```

单 writer、多 reader；各自维护循环位置。

| 状态 | 含义 |
|---|---|
| written=0 | 消息未发布，不可读 |
| written=1，某 reader flag=0 | 该 reader 尚未读取，可以读 |
| written=1，所有 reader flags=1 | 全部 reader 已读，writer 可以复用槽位 |

Writer 等槽位可写，先取消发布，再写数据、清 reader flags，
通过 memory fence 等发布协议保证顺序，最后设 written=1。
Reader 检查可读状态，读取、解码后设置自己的 read flag，推进位置。
所有 reader 读完前，writer 不能覆盖该槽位，因此慢 reader 可能形成背压。

这是广播，不是多个 Worker 竞争消费一条消息：每个 reader 都读一次。
Worker 先检查/短暂自旋，必要时等待 ZMQ 通知，再重新检查共享标志。

**Read flag 表示消息已经被读取，不表示模型执行完成。**
Reader 完成取消息后便可释放 ring slot，而后执行的 RPC 用 response queue 对账。
普通路径仍有序列化、写共享内存和解码开销，不能称为端到端零拷贝；
可选 tensor arena 是另外的优化。

## 14. Worker 输出如何回 EngineCore

### 14.1 使用反方向的 response queue

```text
EngineCore -> Worker：rpc_broadcast_mq
Worker -> EngineCore：各 Worker 的 worker_response_mq
```

Worker RPC 返回后调用 `handle_output()`，最终：

```python
result = (WorkerProc.ResponseStatus.SUCCESS, output)
self.worker_response_mq.enqueue(result)
```

普通生成结果是 `ModelRunnerOutput`，包含 token IDs、logprobs、
KV connector 状态等。异常使用 failure response 回传。
`AsyncModelRunnerOutput` 在发送前通过 `get_output()` 取得具体结果；
启用 async scheduling 时，由 Worker 的输出线程负责这部分处理。

Executor 持有各 response queue 的 reader：

```python
status, result = mq.dequeue(timeout=...)
```

它校验状态、按需汇总各 rank connector 输出，形成 EngineCore 要使用的结果。
Worker 不直接调用 EngineCore 方法；回传通过返回队列完成。

### 14.2 FutureWrapper：为什么延后 dequeue

`collective_rpc()` 先 enqueue 指令，再构造：

```python
future = FutureWrapper(
    futures_queue,
    get_response=get_response,
    aggregate=aggregate,
    response_ready=...,
    wait_for_response=...,
)
return future if non_block else future.result()
```

这个 Future 是延后收取 RPC 响应的句柄，不是将 get_response 自动提交到线程池。
在当前实现中，`result()` 或 `poll()` 等路径驱动收取：

```text
result()
  -> 按请求顺序处理尚未收取的响应
  -> get_response() -> response_mq.dequeue()
  -> aggregate()
  -> set_result() / set_exception()
  -> 返回结果 / 抛异常
```

这样 EngineCore 可以在 Worker 执行时构建 grammar，
或在 batch-queue 模式中提交更多允许推进的批次，而非 enqueue 后立即阻塞。

### 14.3 futures_queue 保证结果不串号

同一个 Worker 串行执行 RPC，返回队列也按顺序给出响应：

```text
提交：RPC A -> RPC B
返回：结果 A -> 结果 B
```

即使调用方先等待 `future_B.result()`，FutureWrapper 也先收取 A，
保存到 future_A，再收取 B；不能直接把队首结果误当 B。
之后 `future_A.result()` 直接返回保存的结果。

`poll()` 先检查最旧响应是否可读；未就绪时返回 False，
避免立即阻塞。RPC timeout 由 collective_rpc 的 deadline 和 dequeue 处理；
当前 `FutureWrapper.result(timeout=...)` 不支持另传 timeout。

## 15. EngineCore 到 API Server 的输出回程

```text
ModelRunnerOutput
  -> Executor 收取/汇总
  -> EngineCore future.result()
  -> Scheduler.update_from_output()
      更新生成 token、停止条件、KV job 状态和资源
      生成按 client 分组的 EngineCoreOutputs
  -> EngineCore 进程内 output_queue
  -> process_output_sockets 线程：Msgpack 编码、ZMQ 发送
  -> API core_client：接收、解码，放进 asyncio outputs_queue
  -> AsyncLLM.output_handler()
  -> OutputProcessor：增量 detokenize、logprobs、stop-string 处理
  -> 对应请求的 RequestOutputCollector
  -> AsyncLLM.generate() 取输出并 yield
  -> Serving 封装流式 SSE / 非流式响应
  -> 客户端
```

注意区分两段 IPC：

| 段 | 内容 | 通道 |
|---|---|---|
| Worker -> EngineCore | ModelRunnerOutput、计算及传输结果 | response MessageQueue |
| EngineCore -> API Server | EngineCoreOutputs、请求 token 输出及统计等 | Msgpack + ZMQ |

EngineCore 主要处理 token IDs 与调度状态，不直接生成最终 HTTP 文本。
前端输出处理器产生 RequestOutput；流式接口可以逐步返回，非流式则聚合。
KV job 的完成与请求恢复见第9节，不会将内部传输状态直接当成客户端文本输出。

## 16. Worker、ModelRunner 与一次模型执行

### 16.1 Worker 何时启动，由谁调用 ModelRunner

多进程模式下，Worker 在 EngineCore 初始化 Executor 时启动，
不是每次在线请求到达时启动：

```text
EngineCore 初始化
  -> MultiprocExecutor._init_executor()
  -> 创建 WorkerProc，proc.start()
  -> Worker 初始化设备、加载模型
  -> 回报启动 READY，进入 RPC 接收循环
  -> 引擎继续进行 KV cache 初始化、预热等准备
```

启动 READY 不等于服务的所有初始化工作已经结束。
实际执行调用链是：

```text
EngineCore -> Executor.execute_model(scheduler_output)
  -> collective_rpc("execute_model", ...)
  -> WorkerProc 接收 RPC
  -> WorkerWrapperBase.execute_model()
  -> GPU Worker.execute_model()
  -> self.model_runner.execute_model(scheduler_output, intermediate_tensors)
```

Worker 管设备、分布式环境、PP 张量收发等执行环境；
ModelRunner 管每一步请求状态、输入张量、attention metadata 和模型调用。

### 16.2 execute_model 的核心步骤

本文读的是 `vllm/v1/worker/gpu/model_runner.py`，不是
`vllm/v1/worker/gpu_model_runner.py`。

| 阶段 | 核心动作 |
|---|---|
| 更新持久状态 | 结束/释放旧请求、加入新请求、更新已有请求和 block table，提交 staged writes |
| 无计算 token | 走 connector `no_forward()`，仍推进 KV 传输 |
| 构建 batch 视图 | `gather_batch_req_state()` 收集本步请求状态 |
| 决定执行形状 | CUDA graph dispatch、必要的 DP 同步、padding |
| 准备 token 输入 | `prepare_inputs()` 打包本步 token、位置、请求边界 |
| 准备 KV 映射 | `prepare_attn()` 生成 batch block tables、slot mappings |
| 模型特殊准备 | Mamba 等状态预处理、LoRA、backend attention metadata |
| 准备模型入参 | `input_ids`、`positions`、可选 embeddings 和 PP 中间张量 |
| KV pre-forward | 处理旧任务屏障、绑定 metadata，必要时提交并等待同步加载 |
| 模型 forward | full graph replay、piecewise graph 或 eager model |
| 保存执行状态 | 保存 hidden states、input batch 等，供后续 sampling 使用 |

普通生成路径上，最后一个 PP rank 的 `execute_model()` 返回 `None`，
不表示没有计算。它把结果存入 `ExecuteModelState`，
随后 `sample_tokens()` 从选定 hidden rows 计算 logits，应用约束并采样。
非最后 PP rank 返回 `IntermediateTensors`，供后续 stage 使用。

普通生成路径的 `post_forward()` 位于 `sample_tokens()` 的输出处理阶段，
不能把它理解成紧挨着 `self.model(...)` 返回的那一行。
`finish_forward()` 和 `post_forward()` 也不是同一个 hook。

## 17. Batch、历史 KV 映射与模型输入

### 17.1 gather_batch_req_state 为什么必要

Worker 的请求状态是跨 step 保留的总表，而本步 batch 只是其中一个子集，
顺序还可能为了 decode、spec decode 等执行形状而调整。
`gather_batch_req_state()` 在 CPU 上把这些状态整理到本步 batch 顺序：

```text
持久请求状态：
  row 2 -> A
  row 5 -> B
  row 8 -> C

本步 batch：
  row 0 -> C
  row 1 -> A

idx_mapping = [8, 2]
```

`idx_mapping` 表示 batch row 到持久请求状态 row 的映射，
不是 GPU 物理 block ID，也不是跨 GPU 的 gather collective。
此阶段整理 token 数、prefill 进度、draft token 数等，
并判断是否满足 uniform decode / CUDA graph 的条件。
请求还处于 prefill，并不必然不能走 decode 形状：
已有上下文上的单个新 prompt token 在满足代码条件时可以按 decode 执行；
PCP 等路径另有约束。

### 17.2 一个 batch 如何混合 prefill 与 decode

把本步各请求需要计算的 token 拼成一条 packed token 轴。例如，
忽略并行切分、draft 与 padding，设 batch 顺序为：

```text
A：prefill，本步计算 4 个 token，之前已有 0 个
B：decode，本步计算 1 个 token，之前已有 100 个
C：chunked prefill，本步计算 3 个 token，之前已有 32 个

packed tokens：
  [A0 A1 A2 A3 | B100 | C32 C33 C34]

query_start_loc = [0, 4, 5, 8]
positions       = [0, 1, 2, 3, 100, 32, 33, 34]
seq_lens        = [4, 101, 35]
```

投影、MLP 等可以在 packed token 矩阵上执行；
attention 根据请求边界、因果关系和各自 block table 读取历史 KV，
不会把 A/B/C 的上下文混在一起。
同一个模型 batch 不要求只有一次 attention kernel：
backend 可以按 prefill/decode 等情况拆分执行。

### 17.3 历史 KV 块在哪里维护

| 位置 | 保存的视图 |
|---|---|
| Scheduler KV manager | 各 group 的 `req_to_blocks[request_id]`，按逻辑顺序保存 KVCacheBlock |
| Worker 持久 block tables | 按持久请求状态 row 保存 GPU 物理 block IDs |
| 本步 input block tables | 按 batch 顺序 gather 后的执行视图 |
| GPU KV tensors | 真正的 K/V 或模型状态数据 |

沿用 `idx_mapping = [8, 2]`，`gather_block_tables()` 将总表中 C、A 的行
整理为本步第0、1行，供 attention 直接按 batch row 使用。
它不是搬 KV 内容，也不改变物理块的位置。

直接查总表在概念上可以设计，但要求后端 attention kernel 也支持请求间接索引。
当前实现提前 gather 成后端需要的 batch 视图，还处理 graph padding、
清理上一个大 batch 的残留行，以及将滑窗外已经失效的块替换为 null block，
不只是一次无意义的复制。

### 17.4 slot_mappings：本步新 KV 写在哪里

在普通、无 context parallel 分片的 attention group 中：

```text
逻辑块号 = token position // block_size
块内偏移 = token position % block_size
物理块号 = request_block_table[逻辑块号]
slot     = 物理块号 * block_size + 块内偏移
```

例如 `block_size=16`，请求 block table 为 `[7, 42, 9]`：

```text
position=18
  -> 逻辑块1，块内偏移2
  -> GPU 物理块42
  -> slot = 42 * 16 + 2 = 674
```

slot 是 KV 存储槽位索引，不是字节地址。
`compute_slot_mappings()` 为各 group、本步 packed tokens 生成映射；
padding token 使用 `PAD_SLOT_ID`，分片布局使用相应的并行映射规则。

要区分两件事：

```text
block table / attention metadata：本步 attention 如何读取已有上下文
slot mapping：本步模型新算出的 KV 写到哪里
```

### 17.5 attention metadata 与 model_inputs

`model_state.prepare_attn()` 将 query 边界、序列长度、最大长度、
block tables、slot mappings 及模型/并行特殊信息，
组织成具体 attention backend 要求的 metadata。

`model_inputs` 则是模型 forward 的显式入参：

```text
input_ids
positions
inputs_embeds          可选，多模态或 prompt embeddings 等
intermediate_tensors   非首个 PP stage 使用
model_state.prepare_inputs() 提供的覆盖或补充字段
```

“准备模型参数”在这里是准备调用参数，不是重新加载模型权重。
历史 KV 已绑定到相应模型层的 cache，attention 通过执行上下文中的 metadata
访问，不是把整份历史 KV 当作普通 `model_inputs` 参数传进去。

## 18. KV load 使用 SchedulerOutput 的哪些字段

### 18.1 加载任务与计算 batch 是两条信息流

```text
SchedulerOutput
  +-- num_scheduled_tokens 等：本步计算任务
  +-- has_sync_kv_loads：本步是否需在 forward 前启动加载
  +-- kv_connector_metadata
        +-- load_jobs[job_id]
        |     +-- req_id
        |     +-- src_spec
        |     +-- dst_spec
        |     +-- sync
        +-- store_jobs
        +-- jobs_to_flush
        +-- offloading_enabled
```

| load 字段 | 含义 |
|---|---|
| `job_id` | 传输完成对账、跨 Worker ack 的任务标识 |
| `req_id` | async load 完成后关联需要恢复的请求 |
| `src_spec.chunk_ids` | 已存在且被 pin 的 CPU 源 chunk IDs |
| `dst_spec.block_ids` | GPU 目标物理 block IDs，按 group 拼接 |
| `dst_spec.group_sizes` | 各 group 在目标块列表中的块数 |
| `dst_spec.block_indices` | 各 group 目标区间的起始逻辑块号，用于 chunk/block 粒度与偏移处理 |
| `sync` | 是否 expedited 提交，并加入本次等待集合 |

例如，假设一个 CPU chunk 覆盖两个 GPU blocks，任务描述为：

```text
job_id = 100，req_id = B，sync = False
CPU chunk_ids = [12]
GPU block_ids = [20, 21]
group_sizes = [2]
block_indices = [4]
```

表示一个 group 中，从请求逻辑块4开始的两个块，加载到 GPU 物理块20、21；
源数据来自 CPU chunk12。具体复制字节范围由实际布局和块大小确定。

### 18.2 IDs 如何变成实际拷贝

`OffloadingConnectorWorker.start_kv_transfers()`：

```text
resolve_device_pointers(dst_spec, Worker 本地 KV caches)
  -> GPU 目标地址、大小和布局描述
submit_load(job_id, src_spec, device_ptrs)
  -> 根据 CPU chunk IDs 和本地 CPU buffer 得到源地址
  -> 提交实际 CPU -> GPU 传输
```

CPU buffer、GPU KV tensors 的基地址、注册信息及 copy handlers 在 Worker 本地维护。
SchedulerOutput 传 ID/描述符，不传 KV 内容，也不传跨进程可直接使用的设备指针。

`jobs_to_flush` 是旧任务的安全屏障，不是本次 load 的源数据；
`offloading_enabled` 用于传输状态校验。
通用 hook 还准备 `scheduler_output`、`request_state_indices`、
`request_ids`、`num_tokens`、`attn_metadata` 等 kwargs，
但当前 OffloadingConnector 的 `start_load_kv()` 使用的是已绑定的 metadata，
不能据此认定它依赖这些 kwargs 来定位拷贝。

## 19. Sync/async 决策、配置与例子

### 19.1 同步不是底层同步拷贝，而是本步是否等它

| 情况 | 提交时机 | forward 前等待 |
|---|---|---|
| 批次含 sync jobs | `pre_forward()` 提交全部 load jobs | 只等 sync jobs |
| 批次只有 async jobs | `post_forward()` 提交 | 不等这些 load jobs |

因此 async job 不一定在 post-forward 才提交：
与 sync job 混合时会一起提前提交，但 async 请求仍不参加本步计算。
底层 `submit_load()` 两种情况都调用异步传输 API。

post-forward 表示 host 流程已经过 forward 提交阶段，
不代表 GPU kernel 已全部结束；加载与计算可能重叠，但不是无条件保证重叠。

### 19.2 预算规则，不是延迟预测模型

`_reserve_sync_load()` 只有同时满足以下条件才预留同步预算：

```text
sync_load_budget_bytes 非零
且外部命中 token 数大于0
且本地已有 token 数 + 外部命中 token 数 < 请求当前 token 总数
且本步已预留同步字节数 + 本请求预计加载字节数 <= 同步预算
```

其中：

```text
预计加载字节数 = num_hit_tokens * kv_bytes_per_token
```

`kv_bytes_per_token` 按配置的 KV groups 计算每 Worker 的估算值；
滑窗、循环状态 group 实际可能加载得更少。
这是限制 forward 前等待搬运量的规则，
不预测 PCIe 延迟，不比较重算与加载成本，也不按实测带宽自动调整。

“允许等待”和“搬多少算大”由同一个预算控制，没有独立开关。
“还有没有 token 可算”由请求状态自动判断，不是配置项。

### 19.3 默认值与配置入口

默认值为 `0`，即不采用同步加载。读取代码在 `offloading/state.py`：

```python
sync_load_budget_bytes=int(
    spec.extra_config.get("sync_load_budget_bytes", 0)
)
```

单层 CPU 示例；多层配置也将此字段放在同一个 extra config 中：

```bash
vllm serve <model> \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cpu_bytes_to_use": 1000000000,
      "sync_load_budget_bytes": 67108864
    }
  }'
```

`67108864` 是64 MiB，仅为示例，不是推荐值。
它是每调度步、每 GPU/Worker 的同步加载预算，
不是 CPU cache 容量，也不是每请求单独的额度；每步重新计数。
配置参考见 [KV Offloading 使用说明](features/kv_offloading_usage.md)。

### 19.4 例子一：共享预算

假设开启64 MiB预算，以下请求都有剩余计算，按 A、B、C 顺序检查：

| 请求 | 预计加载量 | 决策 | 本步剩余同步预算 |
|---|---|---|---|
| A | 40 MiB | sync | 24 MiB |
| B | 30 MiB | async，超过剩余额度 | 24 MiB |
| C | 10 MiB | sync | 14 MiB |

B 没有消耗同步预算，因此 C 仍可能被接纳为 sync。
这些只说明 connector 的加载决策，实际调度还需满足正常资源约束。

### 19.5 例子二：加载后是否有活可算

以下 token 数仅用于解释计数条件，忽略 block 对齐细节：

```text
请求 B 共1000个 token
GPU 已有前200个 token 的 KV
CPU 命中接下来的700个 token 的 KV
还剩100个 token 要计算
```

预算足够时可以 sync：加载700个 token 的 KV，等待完成，
本步按 token budget 计算剩余 token 的全部或一部分。

默认则 async：本步只发加载任务，其他请求照常计算，
B 就绪后再参与后续调度。

若 CPU 命中剩余全部800个 token，当前计数已经覆盖1000个 token，
没有可直接安排的新 token，不走这条 sync 路径。
这不意味着之后不再 forward：
async 完成后的恢复逻辑通常会回退最后一个 token 计算 logits，
特定模型还可能进行更长的 replay。

## 20. 默认异步加载：从调度到恢复计算

### 20.1 决策与任务创建

默认预算为0，且命中已确认时：

```text
OffloadingConnectorScheduler.get_num_new_matched_tokens()
  -> _reserve_sync_load() 返回 False
  -> 返回 (num_hit_tokens, True)
                             即 load_kv_async
```

核心 Scheduler：

```text
load_kv_async=True
  -> num_new_tokens=0
  -> 检查并发加载限制等条件
  -> allocate_slots(..., delay_cache_blocks=True)
  -> connector.update_state_after_alloc(...)
      -> prepare_load() pin CPU 源
      -> TransferJob(sync=False)
  -> request.status = WAITING_FOR_REMOTE_KVS
  -> skip_request()
  -> 本次扫描结束，放入 kv_holding_waiting
```

`deferred_waiting` 是跳过请求的集合，不是上述队列本身。
另外，启用 `defer_async_loads` 且较早的调度步尚未处理完成时，
会先把信息存入 `deferred_loads`，延后实际构建 load，
不能把每次分配都理解为立即创建、提交任务。

### 20.2 不占计算 token budget，但占加载资源

```text
SchedulerOutput
  +-- 计算 batch：A、C 等已就绪请求
  +-- load_jobs：B 的加载任务
```

B 不消耗本步计算 token budget，也不进入本步 forward。
准确说是 B 的传输描述到达 Worker/ModelRunner connector，
不是 B 作为计算请求加入 input batch。
它仍预留 GPU KV 块、pin CPU 源，并受并发 load 和内存约束。

因此同一份 SchedulerOutput 可以承载不同请求的计算任务与传输任务。
这也不是没有限制的 waiting queue 全量预取。

### 20.3 Worker 提交与跨 step 示例

```text
Step N，Scheduler：
  A 正在 decode
  B 长前缀命中 CPU，默认 async
  为 B 分配 GPU 块，创建 load job
  本步仅调度 A 的计算

Step N，Worker：
  pre_forward：处理屏障，绑定 metadata，无 sync 则暂不启动 load
  forward / sampling：处理 A
  post_forward：
    _start_load_kv()
      -> OffloadingConnector.start_load_kv()
      -> OffloadingConnectorWorker.start_kv_transfers()
      -> resolve_device_pointers()
      -> submit_load()
      -> 普通 _load_handler.transfer_async()
  不等待 B 完成

之后 Step M：
  Worker 收集到 B 完成，回传 finished_recving
  Scheduler 记录完成状态

之后一次可接纳 B 的调度：
  恢复 B 的状态
  计算剩余 token，或按完整命中规则 replay
  此时才消耗计算 token budget
```

M 不保证等于 N+1；刚提交的短任务也可能在同次结果收集中已经完成。
完成通知后，B 仍受 token budget、请求数及其他资源限制，
不是自动进入“紧接着的下一步 forward”。
当前调度优先扫描持有 KV 块的等待队列。

即使没有 A 等计算请求，`no_forward()` 也会执行 pre/finish/post hooks，
能够提交和检查传输；没有模型 batch 不等于停止推进加载。

## 21. 如何判断加载完成，以及一直未完成怎么办

### 21.1 实际完成判断在 Worker，不在 Scheduler

CPU handler 的 `get_finished()` 检查记录的 CUDA event：

```python
if not transfer.end_event.query():
    break
```

未完成不返回结果，成功完成返回包含 `job_id` 的 `TransferResult`。
async 提交时 Offloading Worker 保存了：

```python
self._load_jobs[job_id] = entry.req_id
```

因此它能把 job 完成转成请求完成：

```text
CUDA event 完成
  -> TransferResult(job_id, success=True)
  -> OffloadingConnectorWorker.get_finished()
  -> job_id 查到 req_id
  -> KVConnectorOutput.finished_recving 包含该请求
```

### 21.2 多 Worker 汇总与两套完成信息

多 Worker 的 `KVOutputAggregator` 为每个请求维护剩余完成数量。
收到一个 Worker 的通知就减一，达到预期数量才将该请求放入汇总结果。
它保留跨调用计数，因此不同 Worker 不必在同一步完成。
不能在 TP 等场景中一张 GPU 搬完后就恢复整个请求。

要区分：

| 信息 | 消费者与用途 |
|---|---|
| `kv_connector_worker_meta.completed_jobs` | Offloading 调度侧汇总 job ack、complete_load/store、释放 pin、清任务记录 |
| `finished_recving` | 核心 Scheduler 判断等待加载的请求能否恢复 |
| `failed_recving` | 说明接收以失败结束，进入重算或终止策略 |

这些状态随 ModelRunnerOutput 经 Executor 返回 EngineCore，
不需要 Scheduler 去 Worker 地址空间查询 event。

### 21.3 Scheduler 记录完成并解除等待

`_update_from_kv_xfer_finished()` 收到汇总结果后，对仍在等待加载的请求：

```python
self.finished_recving_kv_req_ids.add(req_id)
```

之后调度扫描到它时，`_handle_blocked_waiting_request()` 检查：

```python
if request.request_id not in self.finished_recving_kv_req_ids:
    return False
```

没有标记就继续跳过；有标记则调用 `_update_waiting_for_remote_kv()`，
确认成功加载的可用前缀、执行 replay 计数调整、消耗完成标记，
并恢复为 `WAITING` 或 `PREEMPTED`，随后按正常规则调度。

注意等待期间的 `num_computed_tokens` 可以已经记录预计加载后的进度，
不能单凭它判断数据已就绪；状态和完成通知才是恢复计算的门槛。

### 21.4 明确失败与永远未完成是两种情况

| 情况 | 当前 CPU -> GPU 路径的行为 |
|---|---|
| event 检查抛 RuntimeError 等明确失败 | 记录异常，返回失败 transfer result |
| async job 失败 | 同时上报 finished_recving 和 failed_recving，按配置重算或终止 |
| sync job 被确认失败 | 不能依赖请求恢复回退，当前 Offloading Worker 抛 RuntimeError |
| event 一直未完成且不报错 | 继续等待，没有此路径的 per-job 加载超时自动回退 |

所以 `finished_recving` 的准确含义是接收已结束，不保证成功；
失败也必须解除“还在传输”的状态，再走失败处理，不能使用未加载的 KV。

如果 async event 永远不完成，在没有取消、进程故障等外部处理时，
请求会持续 `WAITING_FOR_REMOTE_KVS`，GPU 目标块和 CPU 源 pin 也持续占用。
其他就绪请求仍可调度，但可用资源会减少。
handler 从自己的传输队列头开始检查，未完成就 break，
还可能延迟同一 handler 后面任务的完成上报。

同步等待使用 `event.synchronize()`，同样不是这里配置的毫秒超时。
`sync_load_budget_bytes` 仅限制同步字节量，不提供 deadline。
第11节的 P2P lookup timeout、FS/Obj lookup 行为与这里的加载 event
是不同阶段，不能拿 lookup 超时当作 CPU -> GPU load 的超时保证。

## 22. SSD 加载路径与 prefix-cache hit tokens 归因

### 22.1 SSD 命中后，复用 primary tier 的加载流程

当前 `TieringOffloadingManager + FS tier` 不直接将 SSD 数据加载到 GPU，
而是分两段：

```text
SSD 文件 -> CPU primary buffer：promotion
CPU primary buffer -> GPU KV cache：Worker load
```

第一段在 lookup 阶段触发：

```text
GPU / CPU 未命中
  -> FS lookup 确认 HIT
  -> TieringOffloadingManager._initiate_promotion()
      为 CPU primary 分配槽位，标记正在写入
      积累 promotion 任务
  -> 返回 HIT_PENDING，请求暂不计算
  -> on_schedule_end()
      -> _flush_pending_promotions()
      -> FileSystemTierManager.submit_load()
      -> I/O 线程池读取文件，写入 CPU primary buffer
```

Tiering manager 收集 I/O 结果，将成功写入的 CPU chunks 发布为可读。
之后请求重试 lookup，复用同一个 primary `HIT` 分支：
分配 GPU 目标块、pin CPU 源、创建 CPU -> GPU load job。
默认 async，通过 Worker connector 搬运，完成后回传 `finished_recving`，
再由 Scheduler 恢复请求计算。

| 阶段 | 请求等待什么 | 完成判断 |
|---|---|---|
| SSD -> CPU | 外部前缀变成 CPU 可读数据 | Tiering manager 收集 I/O 结果，后续 lookup 返回 HIT |
| CPU -> GPU | GPU 目标块中的 KV 就绪 | Worker 检查完成 event，上报 finished_recving |

SSD -> CPU promotion 不经过 GPU ModelRunner。
`sync_load_budget_bytes` 只控制第二段是否为本步计算同步等待，
不使第一段 SSD promotion 变成同步路径。

跨 step 示例：

```text
Step N：B 的前缀只在 SSD，确认命中并发起 SSD -> CPU，B 暂不计算
Step M：CPU 数据就绪，创建 CPU -> GPU async job，B 仍不计算
Step K：Worker 上报 GPU load 完成
后续可接纳 B 时：执行 forward
```

N、M、K 不要求是连续 step；文件存在性 lookup 本身还可能先经历异步探测等待。

### 22.2 数据当前位置与命中来源分开记录

虽然加载到 GPU 时数据已经位于 CPU，
本请求触发的 SSD promotion 对应命中仍归因于 `disk`，不是 `host`。

`_initiate_promotion()` 同时记录请求级来源：

```python
load_sources = self._request_load_sources.setdefault(req_context.req_id, {})
source = self.secondary_tiers[tier_idx].cache_hit_source
for promoted_key in primary_write_result.keys_to_store:
    load_sources[promoted_key] = source
```

FS tier 的 storage medium 映射为 `CacheHitSource.DISK`。
统计时 `TieringOffloadingManager.get_load_source()` 优先查该请求的记录：

```python
load_sources = self._request_load_sources.get(req_context.req_id)
if load_sources is not None and key in load_sources:
    return load_sources[key]
return self.primary_tier.get_load_source(key, req_context)
```

CPU primary 的默认来源是 `CacheHitSource.HOST`。
所以同一个 key 对不同请求可以有不同归因：

```text
请求 B：
  CPU MISS -> SSD HIT -> promotion -> CPU HIT -> GPU load
  B/key 已记录来源 disk -> 对应命中 token 归 disk

稍后的请求 C：
  该数据已在 CPU，C 直接 CPU HIT -> GPU load
  C/key 没有 promotion 来源记录 -> 对应命中 token 归 host
```

这不是追溯数据最早来自哪里，也不是给 key 永久贴上 SSD 标签。
另一个请求复用进行中的 promotion 时，也不能假设自动继承发起者的 `disk`
归因：当前来源映射按 request ID 维护，不是所有等待者共享的全局来源表。

### 22.3 Token 区间归因，不重复计算每一段搬运

核心 Scheduler 在接纳外部命中、建立加载计划后，通过
`get_external_cache_hit_sources(request, num_external_tokens)` 获取来源拆分，
写入 connector prefix-cache stats 的 `hits_by_source`。
这不是每次 lookup 探测返回 HIT 就立刻增加一遍命中 token，
也不是等最终 forward 成功后才进行统计。

例如，忽略 block 对齐和特殊 group，假设连续前缀由以下部分组成：

| 复用部分 | token 数 | 来源 |
|---|---|---|
| GPU 本地已有 | 200 | device |
| CPU 原本已有 | 300 | host |
| 本请求从 SSD 提升 | 400 | disk |

总复用为900 tokens，其中 connector 外部命中为700 tokens。
SSD 的400 tokens 虽然经过 SSD -> CPU -> GPU 两次传输，
也只归因一次，不再额外计入 host。

对于多个 KV groups，代码将 `load_key_ranges` 裁剪到实际接纳的外部命中区间，
按 token 区间合并来源；重叠区间选 `CacheHitSource.outermost()`，
不会将各 group 覆盖的 token 数直接相加。
没有加载 key 区间覆盖的 token（如省略的部分滑窗历史）归
`external_unspecified`，因此不能一概把所有外部命中都归为 CPU 或 SSD。

### 22.4 FS 和 P2P 都命中时，如何选择

`TieringOffloadingManager.lookup()` 先检查 CPU primary：
如果返回 `HIT` 或 `HIT_PENDING`，直接返回，不再查 secondary。
否则按配置的 `secondary_tiers` 顺序检查可读、未被请求过滤或显式排除的 tier。

```text
按配置顺序扫描：
  HIT   -> 选中该 tier，尝试启动 promotion，立即返回
  RETRY -> 记录尚未确定，但继续扫描后面的 tier
  MISS  -> 继续扫描后面的 tier
```

选择的是本次扫描中第一个返回 `HIT` 的 tier，
不是比较 FS 和 P2P 的传输延迟、带宽或成本。
例如配置顺序为 `[fs, p2p]`：

| FS 返回 | P2P 返回 | 本次结果 |
|---|---|---|
| HIT | 不再查询 | 选 FS |
| RETRY，探测尚未确定 | HIT | 选 P2P，不等 FS |
| MISS | HIT | 选 P2P |
| RETRY | RETRY | 尚未选定，之后重试 |

如果两者的 HIT 都已可用，排在前面的 FS 优先，实际不会再查询 P2P。
但 FS 尚未确定、P2P 已命中时，可以先采用 P2P，
并非必须等优先级高的 tier 给出结论。

选中后 CPU 槽位被标记为正在写入，后续 lookup 看见 primary `HIT_PENDING`
就返回；即使另一个 tier 随后也确认命中，也不因此切换来源或启动竞争加载。
若首个 HIT 的 promotion 无法分配 CPU 空间，当前函数直接返回 MISS，
不会在这次调用中继续尝试后面的 tier。

这是每个 key/chunk 的选择，不是整个请求只能选一种来源。

### 22.5 同一请求混合命中 primary、FS 和 P2P

假设普通 full-attention group 的外部前缀需要四个连续 chunks：

| key | 命中位置 | 首次扫描的处理 |
|---|---|---|
| k0 | CPU primary | HIT，已就绪 |
| k1 | SSD | 发起 SSD -> CPU promotion，返回 HIT_PENDING |
| k2 | CPU primary | HIT，已就绪 |
| k3 | P2P | 发起 peer -> CPU promotion，返回 HIT_PENDING |

`_maximal_prefix_lookup()` 遇到 `HIT_PENDING` 不立即停止，
因此同一轮可以推动 k1 和 k3 的 promotion：

```python
case LookupResult.HIT | LookupResult.HIT_PENDING:
    hit_count += 1
    defer_lookup |= result is LookupResult.HIT_PENDING
```

遇到 `RETRY` 也继续扫描，以便发起其他 key 的探测；
遇到 `MISS` 才停止这次连续前缀扫描。最后：

```python
return hit_count if not defer_lookup else None
```

上述例子因为有 pending，lookup 暂时返回 `None`。
这条路径不会先交付 k0，让请求边计算后续 token 边等 k1。

之后重试时，如果这些 key 都已在 CPU 可读：

```text
k0 -> CPU HIT，来源 host
k1 -> CPU HIT，本请求保留 disk 来源记录
k2 -> CPU HIT，来源 host
k3 -> CPU HIT，本请求保留 p2p 来源记录
```

此时确定可复用边界，分配 GPU 目标块，
`prepare_load()` 获取这些 key 对应的 CPU chunk IDs 并 pin，
构造该请求的 CPU -> GPU load job。
Worker 统一从 CPU buffer 加载，不需要按原始 FS/P2P 来源分别搬到 GPU；
来源记录用于命中归因，而不是改变这一步的物理源地址。

CPU -> GPU 默认仍为 async，完成后再恢复请求计算。
滑窗、Mamba 及混合模型不能简单套用四个连续 full-attention chunks：
各 group 按窗口/状态规则查找，并求共同可复用边界，详见第4节。

### 22.6 不是所有 key 都必须查完：进入 forward 有两道门槛

第一道是确定可复用范围，并确保准备采用的外部 KV 已在 CPU 可读。
不要求请求的所有 key 都得到 CPU HIT 或最终 MISS：

```text
k0 CPU HIT，k1 CPU HIT，k2 确认 MISS
  -> 可以确定连续命中到 k1，不必继续查 k3、k4
  -> 未复用的后续部分安排重算
```

即使 k3 另有缓存，普通 full attention 也不能跳过 k2 的空洞复用它。
另外，如果此前扫描过的 key 仍有 pending，
`_maximal_prefix_lookup()` 的 defer 标记仍会使本轮返回 None，
不能把“遇到 MISS”理解成自动忽略前面的未完成任务。

第二道是本次计算所依赖的 KV 到达 GPU：

```text
确定可复用范围，相关外部 KV 在 CPU 就绪
  -> 分配 GPU 块，创建 load job
  -> 默认 async：只发送传输任务，本请求不进入计算 batch
  -> GPU load 完成，Scheduler 收到通知
  -> 正常资源与 token budget 允许时，才进入 forward
```

所以“lookup 已确定”“CPU HIT”“加载任务已发给 ModelRunner connector”
都不等于请求已经可以 forward。准确的顺序是：
先确定哪些前缀复用、哪些重算，再确保计算依赖的 GPU KV 就绪，最后调度计算。

### 22.7 相关代码入口

| 文件 | 入口 |
|---|---|
| `vllm/v1/kv_offload/tiering/manager.py` | `_initiate_promotion()`、`_flush_pending_promotions()`、`get_load_source()` |
| `vllm/v1/kv_offload/tiering/fs/manager.py` | `submit_load()`、`get_finished_jobs()` |
| `vllm/v1/kv_offload/tiering/base.py` | secondary medium 到 cache hit source 的映射 |
| `vllm/v1/kv_offload/cpu/manager.py` | primary `get_load_source()` 返回 HOST |
| `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` | `get_external_cache_hit_sources()` |
| `vllm/v1/core/sched/scheduler.py` | `connector_prefix_cache_stats.record(..., hits_by_source=...)` |
| `vllm/v1/metrics/cache_hit_source.py` | `CacheHitSource`、`outermost()` |

## 23. 关键代码索引

行号为本文基准 commit 的导航参考，后续修改时应以函数名为准。

| 文件 | 重点入口 |
|---|---|
| `vllm/v1/core/sched/scheduler.py` | `schedule()`、`skip_request()`、`_update_waiting_for_remote_kv()` |
| `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py` | `get_num_new_matched_tokens():165`、`_max_loadable_tokens():175` |
| `vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py` | `RequestGroupState`、`update_offload_keys()`、`update_num_hit_chunks()` |
| `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` | `_reserve_sync_load()`、load job 创建、同步预算重置 |
| `vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py` | group 选择、chunk 粒度、窗口策略映射 |
| `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` | `_maximal_prefix_lookup():443`、`_lookup():723`、`get_num_new_matched_tokens():914`、`update_state_after_alloc():1077`、`_build_connector_meta():1361` |
| `vllm/v1/kv_offload/tiering/manager.py` | `lookup():718`、`_initiate_promotion():817`、`on_schedule_end():1214` |
| `vllm/v1/kv_offload/tiering/async_lookup.py` | `lookup():146`、`flush():169`、`drain_results():193`、`_worker():284` |
| `vllm/v1/kv_offload/tiering/fs/manager.py` | `FsAsyncLookupManager.batch_lookup()`、`lookup():232`、`on_schedule_end():366` |
| `vllm/v1/kv_offload/tiering/p2p/` | manager lookup、session/client probes、session/server peer 查询 |
| `vllm/v1/kv_offload/cpu/manager.py` | `_allocate_chunks()`、`prepare_load()`、`complete_load()` |
| `vllm/v1/core/kv_cache_manager.py` | `allocate_slots():391`、`truncate_computed_blocks():813` |
| `vllm/v1/worker/gpu/kv_connector.py` | `pre_forward()`、`post_forward()`、`no_forward()` |
| `vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py` | `start_kv_transfers()`、`prepare_store_kv()`、`get_finished()` |
| `vllm/v1/kv_offload/cpu/gpu_worker.py` | `submit_load()`、`transfer_async()`、完成 event |
| `vllm/v1/executor/multiproc_executor.py` | `FutureWrapper`、`collective_rpc()`、`worker_busy_loop()`、`enqueue_output()` |
| `vllm/v1/executor/uniproc_executor.py` | 单进程直接调用与返回 Future 的差异 |
| `vllm/distributed/device_communicators/shm_broadcast.py` | `ShmRingBuffer`、`MessageQueue.enqueue()` / `dequeue()`、读写发布协议 |
| `vllm/v1/worker/worker_base.py` | Wrapper 的 `execute_model()` |
| `vllm/v1/worker/gpu_worker.py` | Worker 的 `execute_model()` / `sample_tokens()` |
| `vllm/v1/worker/gpu/model_runner.py` | 请求/batch 更新、输入准备与 KV connector hooks |
| `vllm/v1/worker/gpu/block_table.py` | `gather_block_tables()`、`compute_slot_mappings()` |
| `vllm/v1/worker/gpu/model_states/default.py` | `prepare_inputs()`、`prepare_attn()` |
| `vllm/v1/kv_offload/pointer_utils.py` | `resolve_device_pointers()` |
| `vllm/v1/kv_offload/base.py` | `GPULoadStoreSpec`、设备指针与布局描述 |
| `vllm/distributed/kv_transfer/kv_connector/utils.py` | `KVOutputAggregator`、多 Worker 接收完成汇合 |
| `vllm/v1/core/sched/scheduler.py` | `_update_from_kv_xfer_finished()`、`_handle_blocked_waiting_request()`、失败处理 |
| `vllm/v1/engine/core.py` | `step()`、`step_with_batch_queue()`、`process_output_sockets()` |
| `vllm/v1/engine/core_client.py` | API 侧接收输出、`get_output_async()` |
| `vllm/v1/engine/async_llm.py` | `output_handler()`、`generate()` |
| `vllm/v1/engine/output_processor.py` | 请求输出处理与 collector 分发 |
