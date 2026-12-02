# Mooncake SSD KV Cache 分析总结

本文总结 SSD 缓存的落盘、匹配、读取、容量回收及故障处理机制。
分析基于当前仓库提交 `e5bdbbc5` 的 C++ Mooncake Store，主要针对默认的
`bucket_storage_backend`；不应直接套用于 Store-RS、DFS 或其他 SSD 后端。

## 1. 核心结论

- SSD 是 DRAM 之外的二级 KV Cache，用于扩展缓存容量。
- 成功落盘的对象会在 Master metadata 中登记为 `LOCAL_DISK` 副本。
- 即使 DRAM 副本已淘汰，只剩 SSD 副本，存在性查询仍可命中。
- 匹配阶段查询 metadata，不读取 SSD 数据；实际复用时才读取数据。
- 从 SSD 读到临时 CPU buffer，不等于重新建立长期 DRAM 缓存副本。
- 容量不足时支持缓存淘汰和空间回收；严重磁盘故障时支持隔离 SSD 层。
- 故障隔离不是数据容灾：唯一副本位于坏盘时，需要上层重新计算 KV。

## 2. SSD 如何使用，什么时候落盘？

Master 负责选择对象、调度任务和记录副本位置；持有 SSD 的 Real Client
通过后台线程领取任务，执行本地文件 I/O。Master 和 SSD owner 均需开启
offload，默认不开启。

| 模式 | 配置 | 触发时机 | DRAM 副本 |
|---|---|---|---|
| 提前落盘 | `offload_on_evict=false`，默认 | `Put` 完成后排队异步写 SSD，不必等内存满 | 可以继续保留，之后再淘汰 |
| 淘汰时落盘 | `offload_on_evict=true` | 内存水位或分配压力触发淘汰，选中对象后排队落盘 | 落盘过程中固定源副本，成功后才具备淘汰该内存副本的条件 |

```text
Master 生成 offload 任务
  -> Real Client 后台领取
  -> 读取源内存中的 KV
  -> 写入本地 SSD
  -> NotifyOffloadSuccess
  -> Master 登记 LOCAL_DISK 副本
```

写入 SSD 不等于立即释放 DRAM。默认 Bucket 后端把多个对象合并为数据文件和
metadata 文件，减少小文件开销；落盘是异步的，不能把 `Put` 成功理解为
SSD 已持久化成功。

如果开启 `offload_force_evict=true`，淘汰时部分超限或无法入队的对象可以
不落盘直接淘汰，因此不能保证所有被淘汰的 KV 都保存在 SSD。

## 3. KV block 匹配是否包含 SSD？

包含，前提是上层 Connector 通过 Mooncake Store 的存在性查询进行匹配，
且 SSD 副本已成功登记、仍被视为可读。

逻辑上的 Master metadata 如下：

```text
block_hash_A -> [MEMORY(node1), LOCAL_DISK(node1)]
block_hash_B -> [LOCAL_DISK(node2)]
```

上面两个 key 都可以被 `is_exist` / `batch_is_exist` 查到。
Master 的可读性判断检查副本是否完成、是否可用等条件，并不限定必须是
`MEMORY`。

需要区分两层职责：

- 推理框架或 Connector 计算 block hash，并决定连续前缀可复用多少块。
- Mooncake Store 按 key 管理和查找副本，不负责理解 token 前缀语义。

```text
框架生成 block key
  -> 查询 Master metadata
  -> 发现 MEMORY 或 LOCAL_DISK 可读副本
  -> 框架决定复用
  -> 调用 get 加载 KV
```

因此，SSD 中的 KV 不需要先恢复成 DRAM 缓存才能参与存在性匹配。
这里的 metadata 指 Store Master 的对象副本元数据，不是说每个 KV block
都要写入 Transfer Engine 使用的 etcd/HTTP metadata 服务。

存在性查询不会逐个读取磁盘文件验证数据。命中表示 metadata 中存在可读副本，
不保证之后的 I/O 一定成功；查询与读取之间仍可能发生磁盘故障等变化。

## 4. 匹配后什么时候读 SSD，什么时候回到 CPU 内存？

### 4.1 当前请求按需读取

匹配本身不读取 SSD。框架决定复用并发起 `get` 后，如果选中的是 SSD 副本，
才进入磁盘读取路径；有可用内存副本时，通常优先读内存。

典型远程读取路径：

```text
SSD
  -> SSD owner 的 CPU staging buffer
  -> Transfer Engine，通过 RDMA/TCP 传输
  -> 请求方目标 buffer
```

SSD 可以位于其他节点，不要求请求方本机有盘。
CPU staging buffer 是临时 I/O 内存，用完释放，不等于长期缓存。
同进程读取以及特定 GPU 目标有本地复制等优化，不必都走远程 RPC 路径。

### 4.2 异步提升为 DRAM 缓存

这是独立于当前请求读取的机制：

| 机制 | 触发方式 | 限制 |
|---|---|---|
| `promotion_on_hit` | 读取 SSD-only 对象后，可异步排队提升 | 默认关闭；默认频率门槛为 2，还检查 DRAM 水位、队列等条件 |
| SSD prefetch | 开启 `enable_ssd_prefetch` 后，可由带预取选项的存在性查询触发；SSD get 路径也可异步触发 | 默认关闭；受去重、并发容量和实际内存分配结果等约束 |

预取路径不复用 promotion-on-hit 的频率和水位准入，但仍可能因为 DRAM
分配失败而退出、退避。远程预取由 SSD owner 读取自己的盘并在本机提升。

当前 get 不等待这些异步提升完成，而是继续读取 SSD；提升成功主要使
后续请求可以命中 DRAM。

## 5. 磁盘满了怎么处理？

### 5.1 写入前淘汰

当新 bucket 将超过配额或配置的物理占用上限时，Bucket 后端可以先淘汰旧
bucket，再写入新数据。

| 策略 | 行为 |
|---|---|
| `lru` | 淘汰最近最少读取的 bucket，当前代码默认值 |
| `fifo` | 淘汰最早创建的 bucket |
| `none` | 不进行策略淘汰，空间不足时写入失败 |

这里按 bucket 淘汰，不是严格逐个 KV block 淘汰。LRU 时间戳不持久化，
重启后需要通过读取重新建立访问热度。

### 5.2 后台水位淘汰

默认开启 `MOONCAKE_OFFLOAD_ENABLE_DISK_WATERMARK_EVICTION`。
FileStorage 后台心跳检查磁盘层使用量，默认超过配额的 90% 时触发，
尝试回收到配额的 80%。

比例针对后端配额，不是直接针对整盘容量。Bucket 后端没有显式指定配额时，
会以物理磁盘容量的 90% 作为配额。选择 `none` 策略时，水位淘汰不生效。

多盘部署中，配额、使用量和容量淘汰按盘管理。

### 5.3 已删除或过期对象的回收

Master 删除对象元数据，不代表磁盘文件立即消失。Bucket 后端可后台查询
Master，确认某个 bucket 中所有 key 都已无效后删除该 bucket。
只要还有一个有效 key，整份数据文件就可能继续占用空间，除非整个 bucket
被容量淘汰；这里不会通过搬移有效数据进行压缩。

当前实现有一个重要限制：进程启动时 offload 目录已有对象，本次进程会禁用
这条无效对象后台清理路径；容量淘汰仍可工作。

### 5.4 如何保持 metadata 与文件一致？

正常容量淘汰采用两阶段处理：

```text
选中 bucket，准备淘汰
  -> 通知 Master 移除对应磁盘副本
  -> 等待在途读取结束
  -> 删除文件
```

如果通知 Master 失败，会恢复本地跟踪，之后重试，避免正常淘汰后 Master
仍把这些已删除的磁盘副本分配给读请求。

逻辑使用量不一定等于真实文件占用。需要约束实际物理空间时，可配置
`MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES`，同时保留文件系统余量。
该上限针对本后端目录，并不能限制其他进程对同一磁盘的使用。

如果回收不及或磁盘被其他进程占满，仍可能出现 `ENOSPC`：
它不会直接触发磁盘故障隔离，但落盘会失败，失败对象不会登记为成功的
SSD 副本。失败任务会回报 Master，解除任务对源内存副本的引用；
这不意味着源内存副本被永久保留。

## 6. 磁盘坏了怎么处理？

### 6.1 错误分类与 disk fence

默认 Bucket 后端会报告磁盘 I/O 错误，FileStorage 据此判断是否隔离 SSD 层：

| 错误 | 处理 |
|---|---|
| `ENODEV`、`ENXIO`、`EROFS`、`ESHUTDOWN` | 立即触发 disk fence |
| `EIO` 等设备错误 | 进一步检查文件系统，确认异常才 fence |
| 单文件错误，文件系统检查正常 | 不直接隔离整个 SSD 层；当前操作仍可能失败 |
| `ENOSPC` 等其他错误 | 不直接 fence，按普通操作失败和容量回收处理 |

故障判断由实际 I/O 错误触发，不应理解为覆盖所有故障的主动健康巡检；
设备 I/O 卡死的检测不在这套机制的处理范围内。

### 6.2 隔离后的行为

```text
检测到严重磁盘错误
  -> 锁定 disk_fenced 状态
  -> 停止新的 SSD 读取和落盘
  -> 清理待落盘任务，解除源副本的任务引用
  -> 向 Master 注销该客户端的 LOCAL_DISK segment
  -> Master 不再返回这些磁盘副本
```

注销失败会在后续后台心跳重试，不是故障发生瞬间所有查询就都已更新。
已经发出的请求仍可能失败。

该客户端的 DRAM 服务和其他客户端继续工作。可以观察：

- 日志：`action=disk_fence`。
- 指标：`mooncake_ssd_disk_fenced=1`。

### 6.3 故障处理的边界

- 当前自动 fence 只有 Bucket 后端接入，其他后端不能假定有同样的机制。
- 一个客户端管理多块盘时，一块盘确认故障会隔离该客户端整个 SSD 层，
  目前不是只隔离单块盘。
- fence 不自动解除；需要修复或替换磁盘，再重启客户端。
- 多盘分散写入不是 RAID，也不等于冗余备份。
- 如果还有健康副本，数据仍有继续读取的基础，但不能保证当前失败请求
  一定自动无感切换。
- 如果唯一剩余副本在坏盘上，offload 机制不能恢复其内容；上层需要处理
  读取失败或缓存失效，并按需重新计算 KV。

## 7. 一句话总结

**SSD KV 会进入统一 metadata 并参与缓存命中；命中后按需读取，热点可选异步
提升到 DRAM；空间不足时淘汰缓存，严重磁盘故障时撤销副本并隔离 SSD 层，
但不承诺唯一副本丢失后的数据恢复。**

## 8. 代码与文档依据

- [Offload 模式及默认配置](mooncake-store/include/config/offload_config.h)。
- [淘汰时落盘与源副本保护](mooncake-store/src/eviction/offloading_reclaimer.cpp)。
- [Master 副本管理与查询](mooncake-store/src/master_service.cpp)：
  `NotifyOffloadSuccess`、`ReadExistence`、`BatchExistKeyImpl`、
  `IsReplicaReadable`、`TryPushPromotionQueue`。
- [客户端存在性查询、预取及读取](mooncake-store/src/real_client.cpp)。
- [SSD 后台任务和故障隔离](mooncake-store/src/file_storage.cpp)：
  `Heartbeat`、`OnDiskError`、`ApplyDiskFence`、`CheckFilesystem`。
- [Bucket 配置及默认淘汰策略](mooncake-store/include/config/bucket_backend_config.h)。
- [存储后端与回收实现](mooncake-store/src/storage_backend.cpp)。
- [SSD 部署、配额、回收和故障说明](docs/source/deployment/ssd/ssd-offload.md)。
- [SSD Offload 设计](docs/source/design/store/ssd-offload.md)。
- [SSD 预取设计](docs/source/design/store/ssd-prefetch.md)。

注意：现有设计/部署文档的个别段落仍将默认淘汰策略写为 `none`，
与当前代码中的 `LRU` 不一致；本文按当前代码和部署文档的配置说明整理。
