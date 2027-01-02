# dlengine

Vleny 推理引擎，Rust crate `dlengine` 0.1.0。以独立进程运行，通过 gRPC 服务 `dl.engine.v1.InferenceService` 仅向同机调用方提供模型登记、加载与推理。

本仓库实现 [vleny/dl-specifications](https://github.com/vleny/dl-specifications) 定义的推理协议（v1），协议定义如下：

- 线格式：[`proto/dl/engine/v1/inference.proto`](proto/dl/engine/v1/inference.proto)
- 服务契约与字段语义：[`specs/inference-protocol.md`](https://github.com/vleny/dl-specifications/blob/main/specs/inference-protocol.md) 是该协议的唯一定义
- 模型包与 Profile：[`specs/model-package.md`](https://github.com/vleny/dl-specifications/blob/main/specs/model-package.md)、`profiles/`

## 版本

软件版本独立编号，不与协议或 Profile 版本对应。

| 版本 | 支持的协议版本 | 支持的 Profile 版本 |
|---|---|---|
| 0.1.0 | 推理协议 v1：`dl.engine.v1`，`protocol_version="1.0"`，协议版本区间 `["1.0", "1.0"]`，端点描述符 `endpoint_version=1` | v1.0：`yolov8` / `yolov11` × `classification`、`detection`、`segmentation`、`obb`、`pose`（`profile_version` 主版本 1，次版本兼容）；默认域 ONNX opset 1–21；模型输入/输出精度 float32、float16 |

## 快速开始

```bash
just build
./target/release/dlengine --listen 127.0.0.1:0 --endpoint /absolute/path/engine-endpoint.json
```

- **构建**：`just build` 编译 release 的默认版、TensorRT 版与 OpenVINO 版（`target/release/dlengine[.exe]`、`dlengine-tensorrt[.exe]`、`dlengine-openvino[.exe]`），并把 ONNX Runtime DLL 与 OpenVINO 运行时文件放到 exe 同目录。没有 `just` 时，`cargo build --release`、`cargo build --release --features tensorrt` 与 `cargo build --release --features openvino` 的产物均为 `target/release/dlengine[.exe]`，需自行改名并放置 ORT DLL 与 OpenVINO 文件；调试 TensorRT 版用 `cargo run --features tensorrt -- ...`，调试 OpenVINO 版用 `cargo run --features openvino -- ...`。可选 Cargo feature `tensorrt`（默认关闭）启用 TensorRT EP，`openvino`（默认关闭）启用 OpenVINO 插件 EP，详见“设备选择与回退”。
  - Rust edition 2021；`protoc` 优先取 `VLENY_PROTOC`，否则取常规的 `PROTOC`，均未设置时由 `protoc-bin-vendored` 提供；`ort` 以 `load-dynamic` 编译。
- **启动**：stderr 输出 `dlengine: listening on 127.0.0.1:<port>, endpoint <path>`，并用临时文件 + rename 原子发布端点 JSON：

```json
{"endpoint_version":1,"proto_package":"dl.engine.v1","min_protocol_version":"1.0","max_protocol_version":"1.0","transport":"tcp","address":"127.0.0.1:<port>","tls":{"enabled":false}}
```

- **连接**：客户端读取端点文件后连接 `dl.engine.v1.InferenceService`，无需约定端口。
- **退出**：收到 Ctrl-C 或 SIGTERM 时停止接入，gRPC 连接与在途工作共用 `VLENY_SHUTDOWN_GRACE_MS` 宽限期；到期后不再等待慢客户端。退出时仅删除仍指向本实例地址的端点文件；强杀或崩溃不删。
- **单实例**：默认只允许一个实例使用同一状态目录与端点路径（OS 文件锁 `<state_dir>/.dlengine.lock`、`<endpoint>.lock`，进程退出或崩溃自动释放）。被占用时启动失败（exit 1）并打印现有实例的 pid、端点路径与监听地址；需要多开时显式指定不同的 `--endpoint` 与 `VLENY_ENGINE_STATE_DIR`。
- **运行时依赖**：ONNX Runtime 动态库按 `VLENY_ORT_DYLIB_PATH` → `ORT_DYLIB_PATH`（均取非空值）→ `VLENY_ORT_DYLIB_SEARCH_PATH` 所列目录（取首个含库文件的目录）→ exe 同目录（Windows `onnxruntime.dll`，其他 `libonnxruntime.so` / `libonnxruntime.dylib`）→ 系统搜索顺序解析。库在首个模型加载时懒加载：缺失不阻止进程启动，但该模型加载失败并进入终态 `MODEL_FAILED`。

## 模型

### 模型包 `.vlenym`

- ZIP 格式，必须包含 `manifest.json` 与 `model.onnx`（仅 ZSTD 压缩，解压后 ≤4 GiB），可选 `extra/*`；其他顶层条目拒绝。
- manifest 的 `model.sha256` 必须等于解压后 `model.onnx` 的 SHA-256。

### 支持的 Profile

- 支持 Profile 版本 `v1.0`：`yolov8` / `yolov11` × `classification`、`detection`、`segmentation`、`obb`、`pose`，并在 `GetSystemInfo.supported_profiles` 中声明全部 10 个 `family × task_type × profile_major=1` 组合。
- `profile_version` 主版本必须为 1（次版本兼容，不因 minor 差异拒载），否则返回 `UNKNOWN_PROFILE`；已发布 Profile 但未在 `supported_profiles` 中声明的组合返回 `UNSUPPORTED_PROFILE`（`UNKNOWN_PROFILE` 先于 `UNSUPPORTED_PROFILE`，`LoadModel` 与 `InspectModel` 均适用）。

### ONNX 图约束

- 默认域 opset 必须存在且为正整数（缺失、为 0 或负数按 `PACKAGE_INVALID` 拒载）；引擎在 `GetSystemInfo` 声明支持区间 `min_onnx_opset=1`、`max_onnx_opset=21`，区间外按 `UNSUPPORTED_OPSET` 拒载（在 ONNX 图结构与 §9 交叉校验之后、Profile 专属校验之前判定）；禁止 external data。
- 输入/输出精度：`LoadModel` 按图输入与必需输出张量 dtype 探测模型精度（`float32` 或 `float16`），仅允许同精度配对（FP32 入/出、FP16 入/出），manifest 无精度字段；其它 dtype 或混合精度在 Profile 专属校验阶段按 `PACKAGE_INVALID` 拒载（输入指向 `bindings.inputs[i]`，输出指向 `bindings.outputs[i]`，错误信息含实际 dtype 与允许集合）；精度不在引擎 `GetSystemInfo.supported_precisions` 中时按 `UNSUPPORTED_PRECISION` 拒载（`model.onnx`，在该校验之后、`UNSUPPORTED_OPSET` 之后判定）。
- 输入：恰有 1 个非 initializer 输入；float32/float16、rank 4、静态 batch 只能为 1、静态通道必须为 3；静态包的静态 H/W 必须等于 `profile_data.input` 默认尺寸（动态轴须能接受默认尺寸），动态包（声明 `profile_data.input.dynamic`）的 H/W 两轴必须均为动态轴。
- 输出：与输入同精度（float32 或 float16）、静态 batch 只能为 1；静态包中 detection/segmentation/obb 的 `detections` 与 pose 的 `pose_detections` 静态锚点轴 `shape[2]` 必须等于默认输入尺寸的锚点数 `(W/8)*(H/8)+(W/16)*(H/16)+(W/32)*(H/32)`（640×640 为 8400），静态包的动态锚点轴允许；动态包的尺寸相关输出轴必须为动态轴（detection/obb/pose 的锚点轴 `shape[2]`、segmentation 的 `detections` 锚点轴与 `prototypes` 空间轴 `shape[2]`/`shape[3]`），classification 无尺寸相关输出轴。
- 绑定角色齐全且与任务匹配。

### 动态输入尺寸

`profile_data.input` 可选声明 `dynamic`（`min_width`/`max_width`/`min_height`/`max_height`/`multiple_of` 五键必填、均为正整数），声明后为动态包，未声明为静态包：

- 校验顺序：`input` 键集合（未知键路径 `profile_data.input.<k>`）→ `width`/`height` 类型与正整数（上限 65536）→ 非 classification 的 32 倍数（宽先于高）→ `color_format` 仅 RGB/BGR → `dynamic` 对象与五键正整数（路径 `profile_data.input.dynamic.<key>`）→ 非 classification 校验 `multiple_of` 为 32 倍数 → 区间 `min_* ≤ max_*` → 默认尺寸落区间 → 默认尺寸可整除 `multiple_of`。动态字段无 65536 上限，但不得超过 `u32::MAX`。
- 动态包图输入 H/W 与尺寸相关输出轴的动态约束见上节 ONNX 图约束，不符以 `PACKAGE_INVALID` 拒载（路径 `bindings.inputs[i]` / `bindings.outputs[i]`）。

### 登记、预检与卸载

**`LoadModel`**（客户端流）

- 首帧 `model_id` 非空且 ≤256 字节；source 二选一：
  - `path`：流内仅一帧，路径非空；
  - `package_chunk`：每块 1 B–1 MiB，后续帧 `model_id` 必须一致且不得混用分支。相邻分块之间的空闲时间超过 `VLENY_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS`（默认 30 秒）或请求 `grpc-timeout` 截止时间到达时，上传中止并返回 `ENGINE_UNAVAILABLE`，已缓冲的载荷随之释放。
- 调用内同步完成包结构、manifest、Profile、ONNX 图校验，持久化私有副本到 `<state_dir>/models/<hash>/`（`model.onnx`、`meta.json`），随后返回并在后台加载/预热。**返回不代表已 `READY`**。
- 同 `model_id` 且 sha256 与 manifest 语义一致时幂等返回；不一致返回 `MODEL_ID_CONFLICT`。
- 模型已处于终态 `MODEL_STATE_ERROR` 时直接返回 `MODEL_FAILED`（先于 source 读取与包校验）。

**`InspectModel`**（客户端流）

- source 规则同 `LoadModel`，无 `model_id`。
- 只校验 ZIP 条目名规则、manifest 壳与 Profile 解析（可返回 `UNKNOWN_PROFILE` / `UNSUPPORTED_PROFILE`），不解压校验 `model.onnx`（不产生 `UNSUPPORTED_OPSET`）；结果非权威。

**`UnloadModel`**

- `model_id` 为空或 >256 字节返回 `BAD_INPUT`；不存在的 `model_id` 静默成功。
- 存在则移除模型、删除持久化副本，并清除终态错误。

### 设备选择与回退

| 取值 | 行为 |
|---|---|
| `auto`（默认） | 允许 CUDA 0；不可用或失败回退 CPU，stderr 记 `dlengine: CUDA unavailable (...); model <model_id> (precision float32/float16) falling back to CPU (actual device: CPU)` |
| `cpu` | 仅 CPU，不创建 CUDA EP |
| `cuda` / `cuda:N` | 允许指定卡；失败回退 CPU，stderr 记 `dlengine: CUDA device cuda:{N} failed (...); model <model_id> (precision float32/float16) falling back to CPU (actual device: CPU)` |
| `cuda:0,cuda:1` | 允许逗号分隔的多卡列表（去重）；每张模型按剩余显存预算最多的一卡放置 |

- 多卡放置：候选卡中选剩余预算最多且当前空闲显存足够的一张；预算不足时先按 LRU 淘汰该卡上无 in-flight 的 `READY` 模型再试。
- 指定卡创建会话失败时依次尝试其余候选卡（stderr 记 `trying another device`），全部失败或均无预算才回退 CPU（`no CUDA device can hold model ... (precision ...); falling back to CPU (actual device: CPU)`）。回退时记录告警含 `model_id`、模型精度（`float32`/`float16`）与实际设备 `CPU`，不拒载、不静默；FP16 模型回退 CPU 后在 CPU 上执行并可能慢于 FP32。
- 每次模型加载都重新尝试 CUDA，失败不持久化为 CPU 偏好。
- GPU 会话使用独立线程池（intra=1、inter=1）与 Heuristic 卷积搜索、关闭 conv workspace；静态形状图启用 memory pattern（仅用于中间激活缓冲，图输出缓冲由每次 `Run` 独立持有），动态形状图关闭 memory pattern；默认 CPU 会话共享按 `VLENY_CPU_THREADS`（默认 CPU 核数）配置的全局线程池。
- 每次 CUDA 推理前把对应设备的 primary context 设为当前上下文，保证多卡会话落在各自设备上。
- GPU 会话创建时初始化 CUDA 预处理（见“GPU 预处理”）；不可用或运行期失败时仅预处理回退 CPU 并 stderr 告警，会话本身不回退 CPU。
- CUDA 会话创建后核对 EP 图分配：仅当存在子图且均非 `CUDAExecutionProvider`（启用 `tensorrt` feature 时还包括 `TensorrtExecutionProvider`）才判定 GPU 不可用并回退；API 不可用或无子图信息时按 GPU 处理，stderr 记 `dlengine: could not verify CUDA EP graph assignment ...; assuming CUDA`（`tensorrt` feature 下为 `dlengine: could not verify TensorRT/CUDA EP graph assignment ...; assuming GPU`）。
- 可选 Cargo feature `tensorrt`（默认关闭，关闭时行为与产物不变）：开启后 GPU 会话先注册 `TensorrtExecutionProvider`（同一设备序号）再注册 CUDA EP，TensorRT 负责可分割子图，其余节点优先由 CUDA EP 执行，CUDA EP 不支持的节点由隐式 CPU EP 执行；TensorRT EP 初始化或会话创建失败时 stderr 记 `dlengine: TensorRT unavailable (...); falling back to CUDA`，改用纯 CUDA 会话重试，此后 CUDA 失败仍按上述回退链处理（其余候选卡 → CPU）。宿主机需安装 TensorRT 10.14.1.48；建议设置 `VLENY_TENSORRT_HOME`（或 `TENSORRT_HOME`）指向其根目录或 `lib`，未设置时依赖系统 `PATH`；`just build`/`just package` 会暂存同一官方 ONNX Runtime GPU 包 `lib/` 中的 `onnxruntime_providers_tensorrt.dll` 到 exe 同目录，缺失或加载失败时自动回退 CUDA。版本与环境配置见“部署（Windows）”。
- TensorRT 会话设置 `device_id`，并对静态形状图启用 engine cache（`trt_engine_cache_enable=1`，缓存目录 `<cache_root>/<model.sha256>/`，由 `VLENY_TENSORRT_CACHE` / `VLENY_TENSORRT_CACHE_DIR` 控制，见“环境变量”）；TensorRT 版本、GPU 型号与输入形状由 ORT 自带缓存文件名区分。动态形状图不启用 engine cache（仍按现有逻辑回退纯 CUDA），FP16/INT8、动态形状 profile、workspace 上限等使用 ORT 默认值；显存预算与 `with_memory_limit` 仅约束 CUDA EP，TensorRT 实际占用可能超出估算。
  - 缓存默认开启：`VLENY_TENSORRT_CACHE=0` 关闭；`VLENY_TENSORRT_CACHE_DIR` 为非空绝对路径时整体覆盖缓存根目录，否则使用 `<state_dir>/tensorrt-cache`（相对路径会被忽略并 stderr 告警一次，不阻止启动）。`VLENY_TENSORRT_CACHE_TTL_MS` 默认 7 天，`0` 禁用自动清理。
  - 损坏回退：不主动清空缓存，依赖 TensorRT EP 自身重建 engine；仍失败则按现有 `dlengine: TensorRT unavailable (...); falling back to CUDA` 回退纯 CUDA。缓存目录创建失败时告警并退化为不使用 engine cache 的 TensorRT 会话。
  - 卸载与清理：`UnloadModel` 不删除缓存目录，跨卸载与重启复用；同一 `model_id` 重新登记为不同 `sha256`（含重启后恢复时丢弃的重复登记目录）时删除被替换模型的旧缓存目录，同时仍被其他已登记模型使用的摘要不删。启动恢复完成后扫描一次、之后每 24 小时一次清理过期缓存：仅删除 `tensorrt-cache` 根下 64 位小写十六进制命名、不属于当前已登记模型的摘要且目录 mtime 超过 TTL 的子目录，忽略其他文件与符号链接；正在创建会话的缓存目录不删；删除失败仅 stderr 告警不阻塞。用中的缓存目录（命中或新建后）会刷新 mtime。
  - 并发：不额外加目录锁；同一 `state_dir` 已由单实例锁保证单进程，进程内副本构建由驻留锁串行；多个实例不要共用同一 `VLENY_TENSORRT_CACHE_DIR`。
  - 可观测性：TensorRT 会话创建前后各输出一条 `dlengine:` stderr 日志（模型 `model_id`、`sha256`、精度、缓存目录、耗时 ms），由缓存目录创建前后的文件集合（名称、大小、mtime）判断本次为 `hit`（复用已有缓存）、`built`（新建或重新编译）或 `empty`（未产生缓存文件）。
- 可选 Cargo feature `openvino`（默认关闭，关闭时行为与产物不变）：开启后 CPU 会话（`--device cpu`、`auto`/CUDA 回退、副本扩容）先在共享 ORT 环境上一次性注册 OpenVINO 插件 EP（`onnxruntime_providers_openvino_plugin.dll` / `libonnxruntime_providers_openvino_plugin.so`），选择插件暴露的物理 CPU 设备（`OpenVINOExecutionProvider`，插件仅匹配 Intel CPU，非 Intel CPU 无可用设备），并通过 `load_config` 传入 `{"CPU":{"INFERENCE_NUM_THREADS":"<VLENY_CPU_THREADS>"}}`（每个副本独立设置，不使用 ORT 全局线程池）；会话创建后核对 EP 图分配，确认有子图分配给 `OpenVINOExecutionProvider` 才使用，否则回退默认 CPU EP。插件文件按 `VLENY_OPENVINO_HOME` → `OPENVINO_HOME`（目录或插件库文件本身）→ exe 同目录查找；缺失、注册/加载失败、无可用的 Intel CPU 设备或图分配核对失败时 stderr 记 `dlengine: OpenVINO unavailable (...); falling back to CPU` 并改用默认 CPU EP（显式固定选择 `CPUExecutionProvider` 设备，不受 ORT 自动 EP 选择影响）；成功后 stderr 记 `dlengine: OpenVINO session created (<N> threads, <M> ms)`。OpenVINO 会话的 `GetSystemInfo.device` 仍为 `CPU`；`just build`/`just package-openvino` 会把插件与 OpenVINO 运行时文件放到 exe 同目录，版本与环境配置见“部署（Windows）”。
- 启动及 ORT 环境初始化时，取首个非空的 CUDA 根目录（`VLENY_CUDA_HOME` → `CUDA_HOME` → `CUDA_PATH` → `CUDAToolkit_ROOT`），把其下 `bin/x64`、`bin`（存在时）与首个非空的 cuDNN 根目录（`VLENY_CUDNN_HOME` → `CUDNN_HOME` → `CUDNN_PATH` → `CUDNN_ROOT`，含 `cudnn64_9.dll` 时用根目录，否则 `bin`、`bin/x64`）去重前置到 `PATH`；启用 `tensorrt` feature 时，另取首个非空的 TensorRT 根目录（`VLENY_TENSORRT_HOME` → `TENSORRT_HOME`，含 `nvinfer_10.dll` 时用根目录，否则 `lib`、`lib/x64`、`bin`、`bin/x64`）去重前置到 `PATH`。

### 常驻与恢复

- **显存预算**：每张卡预算 = `总显存 × VLENY_VRAM_BUDGET_FRACTION`（默认 `0.85`）− 512 MiB 预留；单模型估算 = ONNX 文件字节数 + 512 MiB 会话开销，按副本数线性累计（权重不跨会话共享）。CPU 模型不计显存预算，默认不限个数。
- **模型个数上限**：`VLENY_MAX_RESIDENT_MODELS` 默认 `0`（不限）；设为正整数时按 `READY` 模型数量执行上限。
- **淘汰**：加载新模型前，显存预算不足或达到模型个数上限时，按 LRU 淘汰对应卡上/全局中无 in-flight 的 `READY` 模型（置 `IDLE` 并释放会话，随后 `cuCtxSynchronize` 等 GPU 内存归还）。
  - 预算不足且无可淘汰模型时回退 CPU 加载（stderr 记 `no CUDA device can hold model ...; falling back to CPU`）。
  - 达到模型个数上限且无可淘汰模型时返回 `ENGINE_UNAVAILABLE`（`no evictable model: ...`），目标模型保持 `IDLE` 可重试。
- **副本等待队列**：无空闲副本时请求按优先级排队——临近 gRPC deadline 的请求优先（EDF，按截止时间从早到晚），无 deadline 的请求按到达顺序（FIFO）排在后面；等待超过 1 秒的请求提升为最高优先级（同类 FIFO），避免被持续到来的紧急请求饿死。仅队列头部的请求可认领空闲副本或触发扩容；`InferTiming.wait_ns` 仍为从请求开始到取得副本的等待时间。
- **会话副本池**：同一模型默认最多 2 个会话副本（`VLENY_MODEL_REPLICAS`）；有并发请求且无空闲副本时懒扩容一个副本（受副本数与显存预算约束）。扩容失败（如 OOM）时保留已有副本继续服务并记录告警，请求等待空闲副本；失败后按指数退避（1s、2s、4s…上限 30s）再重试扩容，成功后清零。非主副本空闲达到 `VLENY_REPLICA_IDLE_TTL_MS`（默认 60s，0 表示禁用）后自动释放并扣减显存计数，主副本始终保留，后续请求按需重建；CPU 模型同样支持副本池。会话副本各自持有独立 ONNX Runtime 会话，同一会话不并发执行 `Run`。单次 `Run` 成功（单图、单请求单批或跨请求合批）后先退出 scratch 临界区并释放推理输入预算许可，再交还副本供下一请求执行；本请求的 CPU 后处理继续读取已分离的 ONNX Runtime 输出，同时持有副本会话引用直至输出与后处理结束。每个副本最多允许一批已分离输出，无可用槽位时或多次 `Run` 路径（分窗、逐项推理）仍在请求期间持有副本；请求的 `SlotLease`、shm 租约与原始输入均保持到响应完成。推理阶段发生 panic 的副本会被标记为不可用并在请求结束后丢弃（若仍有已分离输出在解码，显存计数扣减与设备同步延后到后端会话实际销毁；若为最后一个副本则模型回到 `IDLE`，下次请求重建），后续请求不再复用该会话。
- **恢复**：重启后从状态目录恢复：正常模型为 `IDLE`，收到请求时按需加载；终态错误持久化并保持 `ERROR` 直到 `UnloadModel`（模型精度 `precision` 在登记时固化并持久化，终态模型同样保留）；持久化副本损坏恢复为 `ERROR`（`PACKAGE`）。
- **模型级自愈**：默认关闭（协议要求终态错误保持到 `UnloadModel`）；`VLENY_MODEL_SELF_HEAL=1` 时，仅对 `Backend` 类终态失败（会话创建或预热等确定性后端失败；`Package` 类不重试）在后台自动重载，由服务器启动的后台任务在退避到期时触发：单个模型最多自动重载 `VLENY_MODEL_SELF_HEAL_MAX_RETRIES` 次（默认 `1`，`0` 表示不重试），每次失败按指数退避 `1s`、`2s`、`4s`…上限 `60s`，成功回到 `READY` 后重置计数并清除持久化的 `state_error`（重启后按正常模型恢复），耗尽上限后保持终态 `MODEL_FAILED` 等待人工处理并保留持久化的终态标记。退避期间推理请求仍按协议返回 `MODEL_FAILED`，不影响自动重试计划；`UnloadModel` 清除重试计划与计数，关停期间不再启动新的自愈尝试。
- `MODEL_STATE_WARMING`：主会话副本加载完成、warmup 执行期间处于该状态（`GetSystemInfo` 可见，并按单副本计入显存占用），warmup 完成后转为 `READY`。

## 推理

### 三种入口

| 入口 | 类型 | 说明 |
|---|---|---|
| `Infer` | 一元 | 错误以 gRPC 非 OK 状态返回，`google.rpc.Status.details` 内含 `type.googleapis.com/dl.engine.v1.EngineError`；`request_id` 原样回显（未设为空串） |
| `InferStream` | 双向流 | 每帧必须带非空 `request_id`（≤256 字节）；同一流内 in-flight 的 `request_id` 重复返回帧级 `BAD_INPUT`；每流最多 64 帧 in-flight；**响应顺序不保证与请求帧一致**；帧级错误放在 `InferResponse.error`（不结束流）；客户端半关闭后等待在途响应写完再结束 |
| `Submit` + `Collect` | 异步集合 | 见下方说明 |

`Submit` + `Collect` 细节：

- `Submit`
  - `collection_id` 非空且 ≤256 字节；`request` 必填。
  - 显式 `request_id` ≤256 字节且在集合内幂等（重复提交返回首次受理的 `SubmitResponse`）；未提供时生成 `auto-<16 位十六进制>`。
  - 集合已 sealed/consumed 返回 `COLLECTION_CONFLICT`。
  - 单集合上限 4096；全局 pending 上限 4096、结果字节上限 512 MiB，超限返回 `ENGINE_UNAVAILABLE`；空闲 600 秒的集合过期。
- `Collect`
  - `expected_count` ≥1；同一集合同时只允许一个 `Collect`（否则 `COLLECTION_CONFLICT`）。
  - `expected_count` 与已 sealed 值不符，或已受理数超过 `expected_count`，返回 `BAD_INPUT`。
  - 按受理顺序流式返回终态结果（含错误帧）；完整取回后集合置 consumed。

### 请求与载荷

- `items` 1–64 项；可选 `sha256` 须为 64 位小写十六进制并与登记值一致，否则 `BAD_INPUT` / `SHA256_MISMATCH`。
- 可选 `input_size`（整请求共享）：未设置时取模型包 `profile_data.input.width`/`height` 默认尺寸；设置后两子字段必须成对且非 0。静态包显式传入必须与默认尺寸逐轴相等，动态包须落在 `dynamic` 闭区间内且可整除 `multiple_of`；任一违规返回 `BAD_INPUT` 且不带 `item_index`，字段路径为 `input_size.width`/`input_size.height`（成对性两侧为 0 先报 width，之后宽轴先于高轴）。校验位置在 `params` 之后、`items` 逐项校验之前。请求级校验顺序：`model_id` → 模型登记与状态 → `sha256` → `items` 数量 → `params` → `input_size` → `request_id` 长度。
- `EngineError` 含 `code`、`message`、`request_id`、`item_index`（仅项级错误有值）。
- 每个 `ItemResult` 必须携带 `width`、`height`（对应输入项原图像素宽高，各为 1–65536；`pixels`/`shm` 取该项 `frame` 宽高，`encoded` 取解码后像素矩阵宽高），覆盖所有任务、空结果项、`InferStream` 成功帧与 `Collect` 成功条目。
- 响应大小：单条 `InferResponse` 完整成功响应按 protobuf 序列化消息体字节数（不含 gRPC 5 字节长度前缀）计量，超过 135266304 字节与内部上限的较小者时整请求返回 `RESPONSE_TOO_LARGE`，不截断结果；等于上限不算超限。`InferStream` 返回帧级错误且不关闭流；异步请求在存入集合前判定，`Collect` 仅返回该请求的错误条目，仍计入 `expected_count`。
- 每项载荷三选一：

| 类型 | 规则 |
|---|---|
| `pixels` | 需 `frame`（宽高 1–65536，`color_format` 为 RGB/BGR/GRAY，`stride` 为 0 表示紧凑，否则 ≥ 宽×通道）；字节长度须在 `(h-1)*stride+w*c` 与 `h*stride` 之间（`stride=0` 时 `stride` 取 `w*c`） |
| `shm` | 需 `frame` 且同机连接；`data_size` ≤128 MiB；禁止重复引用同一槽位；槽位被占用返回 `ENGINE_UNAVAILABLE`；租约在响应完成时释放。池登记参数：`pool_name` 非空 ≤256 字节、`slot_count` 1–64、`slot_size` 1–128 MiB；会话空闲 600 秒过期 |
| `encoded` | **禁止设置 `frame`**；`data` 非空 ≤128 MiB；`format` 可省略（按魔数识别，声明不符报错）；解码后宽高 1–65536、字节 ≤128 MiB |

### 预处理与批处理

- **颜色兼容**：manifest 的 `profile_data.input.color_format` 仅允许 `RGB` 或 `BGR`；Gray 输入转 RGB/BGR，RGB↔BGR 自动互换。服务端主路径（classification 与非 classification）及 `preprocess_canvas` 的 letterbox 路径都将通道映射融合在缩放采样中，不分配整图中间副本，输出与先转换再缩放逐位一致。
- **尺寸处理**：classification 用 resize + center crop，其余任务 letterbox；目标尺寸均为本次请求的有效尺寸（`input_size` 或模型默认尺寸），整请求全部输入项共享，解码的画布、锚点尺度、`prototypes` 上采样与坐标还原同样以有效尺寸为准。
- **张量格式**：输出 NCHW，元素类型与模型精度一致（float32 或 float16），除以 255，无 mean/std；预处理以 float32 计算、直接按目标元素类型写入目标缓冲（FP32/FP16 缓冲，批缓冲对应槽位或单图复用缓冲），不先生成 FP32 中间张量再转换，也不生成中间张量后再复制。后处理按模型精度逐元素读取输出张量（FP16 解码时逐元素转换，不复制整张量）。
- **请求内合批**：仅当 ONNX 图所有绑定的 batch 维均动态且项数 >1 时启用。整批输入张量 ≤512 MiB 时执行一次，若超过非零的 `VLENY_INFERENCE_BUDGET_BYTES` 则报错，不拆批。整批 >512 MiB 时按输入顺序分窗，每窗在 512 MiB 和非零预算内取最多项，尾窗按实际项数执行。仅容纳一项或 batch 维静态时逐项推理。结果顺序与输入一致，任一项失败则整请求失败。有效尺寸已通过校验但单图张量超过 512 MiB 或尺寸溢出（即使逐项执行也确定无法支持）返回 `UNSUPPORTED_INPUT_SIZE`；仅因可用资源暂时不足（如推理预算暂不可得）返回 `ENGINE_UNAVAILABLE`；两者均不带 `item_index`，且不改变模型登记或将模型置为终态。
- **跨请求动态合批**：对 `graph.batchable` 模型（所有绑定 batch 维动态），当并发请求在副本等待队列中排队时，队首请求领取空闲副本后按队列优先级（EDF / FIFO / 1 秒老化）连续取走同模型其他已就绪的等待请求，合并为一次推理（输入 batch 维为各请求项数之和），执行后按请求拆分结果，各请求的 `params` 独立生效。仅合并有效尺寸相同的请求；有效尺寸不同的等待请求不合并、不报错，留在队列等待同尺寸队首，分别执行。不引入等待窗口或定时器，单独到达的请求不增加额外延迟；非 batchable 模型或条件不满足时按原路径单独执行。合并条件：总项数不超过 `VLENY_BATCH_MAX_ITEMS`（默认 64，0 禁用跨请求合批），合并输入张量不超过 512 MiB。已取消、超过 `grpc-timeout` 或关停宽限的等待请求不纳入并各自返回错误；预处理错误仅使对应请求失败；推理返回错误或 panic 使整批请求得到相同 `ENGINE_UNAVAILABLE` 错误并按现有规则丢弃重建副本；后处理或响应大小错误仅使对应请求失败。整批只占用一个副本和一份 `VLENY_INFERENCE_BUDGET_BYTES` 许可，等待预算期间成员超时或取消会先移出该成员再以更小尺寸重试。`timing.wait_ns` 为从请求开始到批次开始执行的时间，`infer_ns` 为该请求经历的批执行时间，预处理/后处理为各自实际耗时。批次执行期间成员不再响应取消（与取得副本后运行至完成的现有语义一致）。
- **并行预处理**：同一请求内多项预处理按项分片并行执行（每项结果写入独立槽位，顺序与错误语义不变）；并发度取 `VLENY_PREPROCESS_THREADS`（默认 `min(CPU 核数, 4)`，解析失败或 0 按默认），上限为请求项数。非合批路径在全部张量未超出总载荷上限时同样先并行预处理全部项、再逐项推理；超出时退回逐项串行。
- **并行后处理**：多图请求的后处理（解码、NMS、掩码上采样与 RLE、关键点等）同样按项分片并行执行，并发度与预处理一致；结果顺序与错误语义不变。非合批路径每推理完 `并发度` 项即并行解码该批输出，以限制同时保留的输出张量。

### GPU 预处理

- **适用范围**：仅实际使用 CUDA/TensorRT 的 GPU 会话（Windows，`cuda`/`auto` 成功创建 GPU 会话且未禁用）启用；CPU 会话、GPU 回退 CPU 的会话与 OpenVINO 会话保持原 CPU 路径不变。CUDA 预处理初始化或运行失败不改变会话设备与模型状态，只影响预处理执行位置。
- **融合范围**：letterbox（OpenCV half-pixel 双线性、`114` padding、通道映射、`/255`）与 classification（PIL 两遍定点 resize + center crop、通道映射、`/255`）在 GPU 一次完成；原始像素只做一次 HtoD 上传，不再回传主机，结果直接写入设备输入张量（NCHW，FP32/FP16 与模型精度一致，批槽位连续），经 ORT `IoBinding` 在共享 CUDA stream 上交给 CUDA/TensorRT EP 推理，输出拷回 pinned 主机内存后由既有后处理读取。三级预处理参数优先级、letterbox padding 与 shm 零拷贝语义不变。
- **分支覆盖**：单图、同请求合批、分窗推理、并行预处理多图以及跨请求动态合批都走设备槽位；GPU 路径同样申请一份 `VLENY_INFERENCE_BUDGET_BYTES` 许可并受取消/`grpc-timeout` 约束。
- **与 TensorRT engine cache**：`TensorrtExecutionProvider` 与 CUDA EP 使用同一 stream，engine cache 的命中、新建及回退纯 CUDA 都复用该 stream；预处理在会话执行前完成，缓存优先级与目录/清理规则不变，缓存的 engine 不改变预处理路径与下述容差。
- **结果容差**：letterbox 采样坐标与 CPU 一样以 f64 计算（主机预算每轴缩放，GPU 仅做 f64 乘减与钳位），只有双线性权重与插值在 GPU 用 f32 计算（CPU 为 f64），归一化查主机上传的 256 项 `/255` 表（与 CPU 除法逐位一致），仅当采样值落在 `.5` 量化边界附近时可能差 1 个 u8 台阶，逐元素与 CPU 路径相差 ≤ `1/255`（FP16 输出另叠加 1 个 FP16 ulp 舍入）；classification 的定点权重在主机按 CPU 相同规则生成、GPU 仅做精确 i32 累加（权重非负，65536 像素上限下最坏和小于 2^31，与 CPU 的 i64 累加逐位相同），结果与 CPU 路径逐位一致（容差 0）。一致性用例（`src/cuda_preprocess.rs` 测试模块）覆盖 CPU/GPU 两路径、FP32/FP16、颜色映射、批槽位、非方形目标单轴缩放与大尺寸 letterbox 下采样，无 CUDA 设备时跳过。
- **设备暂存与上限**：每个会话副本复用一组设备暂存（源图、classification 中间缓冲、采样计划、256 项归一化表），设备输入张量由 ORT 会话 CUDA 分配器按次分配并归 ORT 所有（`IoBinding` 仅别名绑定，不做整张拷贝）；单次请求所需的源图、输入张量、中间缓冲、采样计划与归一化表总字节受 `VLENY_TENSOR_SCRATCH_MAX_BYTES` 约束（默认每副本 64 MiB），超过上限的请求改用 CPU 路径（debug 日志），`VLENY_TENSOR_SCRATCH_MAX_BYTES=0` 禁用设备暂存与 CUDA 预处理。`VLENY_CUDA_PREPROCESS=0` 仅禁用 CUDA 预处理。副本显存估算（设备放置与 LRU 预算）计入该上限与归一化表；采样计划在主机保留副本，同一计划重复请求不再重复上传。需要扩容时先分配新缓冲再释放旧缓冲，分配失败仅本次请求回退 CPU（debug 日志，不禁用）且原有缓冲不变。
- **回退**：初始化失败（非 Windows、驱动缺少所需符号、PTX 加载失败等）stderr 告警一次 `dlengine: CUDA preprocessing unavailable (...); falling back to CPU`，GPU 会话仍正常创建并使用 CPU 预处理；运行期驱动、内核、拷贝、同步、绑定或推理执行失败同样告警一次并禁用该副本的 CUDA 预处理，当前请求改走 CPU 路径重做预处理与推理，结果与错误语义同 CPU 路径。校验类失败（颜色降维、超 512 MiB 画布、零尺寸图像、载荷长度不符）直接交给 CPU 路径以保留原始错误与 `item_index`。
- **实现与重新生成**：`src/cuda/preprocess.cu` 经 clang 离线编译为 `src/cuda/preprocess.ptx` 并随仓库提交、`include_str!` 嵌入二进制，运行时由 NVIDIA 驱动 JIT（仅用已有 `nvcuda.dll` 驱动 API，不需要 NVRTC、CUDA Toolkit 或构建期 CUDA 依赖）。重新生成（开发者机器，clang 支持 CUDA device-only）：
  `clang -x cuda --cuda-device-only -nocudalib -nocudainc --cuda-gpu-arch=sm_60 -O3 -S -o src/cuda/preprocess.ptx src/cuda/preprocess.cu`；PTX 目标 `sm_60`（FP16 内核要求 `sm_53+`），驱动无法加载或 JIT 的旧卡自动回退 CPU。

### 推理参数

| 参数 | 类型 / 范围 | 默认 | 可被 manifest `inference.params` 覆盖 | 可随 Infer 传入 |
|---|---|---|---|---|
| `conf_threshold` | Number，有限且 ∈[0,1] | classification：无（未传取 top-1，并列取小 class_id；传入后返回分数严格大于阈值的全部类别，分数降序）；其余任务：`0.25` | classification：否；其余：是 | 是 |
| `iou_threshold` | Number，有限且 ∈[0,1] | `0.5` | 是 | 是 |
| `max_det` | 正整数 | `1000` | 是 | 是 |
| `agnostic_nms` | Bool | `false` | 是 | 是 |

- `iou_threshold`、`max_det`、`agnostic_nms` 仅 detection/segmentation/obb/pose 声明；classification 仅声明 `conf_threshold`。
- 优先级：请求参数 > manifest `inference.params` > 默认。`LoadModelResponse.params` 返回合并后的有效默认参数。
- 校验：最多 64 个参数；参数名 ≤64 字节；不允许未声明、重复或包不可覆盖的参数（`BAD_INPUT`）。
- 判定语义：分数严格大于 `conf_threshold`；NMS 在 IoU 严格大于 `iou_threshold` 时抑制；最多 `max_det` 个结果。

### 编码图像支持

`GetSystemInfo.supported_image_formats` 返回 JPEG、PNG、WEBP、BMP、TIFF、JPEG2000。推理解码规则：

| 格式 | 规则 |
|---|---|
| JPEG | 仅 8-bit baseline/progressive；拒绝 lossless、arithmetic、CMYK |
| PNG | 仅 8-bit；拒绝 16-bit、APNG；丢弃 alpha；palette 展开为 RGB |
| WebP | 仅静态；丢弃 alpha |
| BMP | 8/24/32 bpp 未压缩；8 bpp 灰度调色板视为 GRAY，否则 RGB |
| TIFF | 单页；8-bit Gray/RGB；拒绝 16-bit、alpha、palette；压缩仅 None/LZW/Deflate/PackBits |
| JPEG 2000 | 仅 `.jp2` 容器；推理仅 8-bit；Gray/RGB；拒绝 alpha |

不应用 EXIF 方向。多图请求中的编码载荷按项并行解码，并发度与预处理一致；校验顺序、最低失败项下标与总量上限语义不变。

## 配置

### 命令行

单可执行文件 `dlengine`，使用 clap 严格解析：未知参数、缺少必填参数、重复参数或取值非法均以 stderr 报错并 exit 2。

**Server 模式**（默认，无子命令）：

| 选项 | 默认 | 说明 |
|---|---|---|
| `--listen HOST:PORT`（别名 `--addr`） | `127.0.0.1:0` | 按最后一个 `:` 拆分；host 须为合法 IP（IPv6 可写 `[::1]:PORT`），缺 `:` 或端口非法 exit 2 |
| `--port PORT` | 取 `--listen` 中的端口 | 须为 0–65535；与 `--listen` 同时给出时以 `--port` 为准 |
| `--endpoint PATH` | 见环境变量 | 必须为绝对路径，否则 stderr 报错并 exit 2 |
| `--device auto\|cpu\|cuda[:N][,cuda[:N]...]` | `auto` | 非法值 stderr 报错并 exit 2 |
| `--version`、`-V` | – | 打印 `dlengine-0.1.0`，exit 0 |
| `--help`、`-h` | – | 打印用法，exit 0 |

**Predict 子命令**（一次性推理）：进程内创建引擎，直接加载本地 `.vlenym` 推理后退出，不依赖 server、不读写端点文件与持久化状态目录（使用临时 state_dir 并在退出时清理）。

```bash
dlengine predict -m /path/model.vlenym -s /path/img.png --device cpu --conf 0.5 --json
dlengine predict -m /path/model.vlenym -s /path/images_dir -s /path/extra.jpg
```

| 选项 | 默认 | 说明 |
|---|---|---|
| `-m`、`--model PATH` | 必填 | 本地 `.vlenym` 模型包 |
| `-s`、`--source PATH` | 必填，可重复 | 图像文件或目录；目录不递归，扫描 `jpg/jpeg/png/webp/bmp/tif/tiff/jp2` 并按路径排序，空目录报错；多图按顺序作为一次请求的多个 item，最多 64 张 |
| `--device auto\|cpu\|cuda[:N][,cuda[:N]...]` | `auto` | 同 server 模式 |
| `--conf CONF` | manifest 或引擎默认 | 有限数 ∈[0,1]；classification 返回分数严格大于阈值的全部类别，其余任务为置信度阈值 |
| `--iou IOU` | manifest 或 `0.5` | 有限数 ∈[0,1]；detection/segmentation/obb/pose 的 NMS IoU 阈值 |
| `--max-det N` | manifest 或 `1000` | 正整数，每图最大结果数 |
| `--agnostic-nms [BOOL]` | manifest 或 `false` | 类无关 NMS；裸写视为 `true`，也可写 `--agnostic-nms false` |
| `--json` | 关 | 输出 JSON：`model`（family/task/sha256/profile_version）、`results`（每图 `source`、`width`、`height`、`detections`/`scores`，`mask_rle` 为十六进制字符串）、`timing`（纳秒） |
| `--format jsonl\|coco\|yolo` | – | 将结果导出为标注到 stdout，与 `--json` 互斥：`jsonl` 每行一图（含 `source`/`width`/`height`/`detections`/`scores`）；`coco` 输出单个 COCO detection JSON（`images`/`annotations`/`categories`，`bbox` 为 `[x, y, w, h]`，`segmentation` 为十六进制 RLE，`quad`/`keypoints` 附加字段）；`yolo` 按任务逐图输出归一化标注行（classification `<cls> <score>`；detection/segmentation `<cls> cx cy w h`；obb `<cls> x1 y1 x2 y2 x3 y3 x4 y4`；pose `<cls> cx cy w h kx ky kv ...`），每图前以 `# 路径` 注释行标出 |
| `--render` | 关 | 在源图上叠加掩码、bbox、旋转框与关键点（17 点姿态按 COCO 骨架连线）并编码为 PNG，写到源图同目录 `<stem>.render.png`；stdout 逐行输出生成的 PNG 路径。与 `--json` 互斥；同时指定 `--format` 时优先导出 |

- 未显式传入的推理参数按引擎优先级生效：请求参数 > manifest `inference.params` > 引擎默认；classification 传入 `conf` 以外的参数由引擎报 `BAD_INPUT`。
- 默认文本输出：模型信息、逐图结果（`bbox`/`quad`/`keypoints`，`mask_rle` 只显示字节数）与总耗时（ms）。
- 退出码：0 成功；1 模型/图像/推理错误（stderr `dlengine: ...`）；2 参数错误。
- 导出与渲染均为离线本地操作：坐标沿用原图坐标系，类别名来自 manifest `labels`；`--render` 会重新读取并解码源图，输出路径基于源文件名生成，不会覆盖原图。

**Inspect 子命令**（离线模型包体检）：对本地 `.vlenym` 做与 `LoadModel` 相同的完整校验——ZIP 结构与条目规则、manifest 与 Profile、`model.onnx` 压缩方式与解压大小上限、SHA-256、ONNX 图约束（输入/输出形状与类型、opset 范围、禁止 external data）——不加载 ONNX Runtime、不需要 GPU、不联网。

```bash
dlengine inspect -m /path/model.vlenym --json
```

| 选项 | 默认 | 说明 |
|---|---|---|
| `-m`、`--model PATH` | 必填 | 本地 `.vlenym` 模型包 |
| `--json` | 关 | 输出 JSON：`ok`、`path`，成功时含 `model`（family/task/profile_version/precision/sha256/opset/inputs/outputs/labels/keypoint_names/params，张量 `dtype` 支持 `float32`/`float16`），失败时含 `error`（`code`、`message`、`field_path`） |

- 默认文本输出：成功时打印模型摘要（family/task/profile_version/precision/sha256/opset、输入输出张量、标签与关键点数量）；失败时 stderr 输出 `dlengine: <ERROR_CODE>: <message> (field \`...\`)`。
- 退出码：0 校验通过；1 校验失败（stderr 或 JSON 的 `error` 给出原因）；2 参数错误。

**Doctor 子命令**（启动前环境自检）：只读探测部署环境，逐项输出结果与修复建议——`VLENY_*` 等环境变量解析与取值范围、ONNX Runtime 动态库能否按现有查找顺序解析并加载、CUDA 驱动/设备名称与显存、状态目录与端点路径、父目录权限、单例锁是否被占用；`capabilities` 检查展示支持的 Profile、opset 区间与 `supported_precisions`；传入 `--model` 时复用 `inspect` 校验模型包并展示模型 `precision`。环境变量检查只验证 CUDA/cuDNN（启用 `tensorrt` feature 时含 TensorRT、启用 `openvino` feature 时含 OpenVINO）目录存在，不探测 TensorRT EP 是否可加载；启用 `tensorrt` feature 时另以 `tensorrt_cache` 检查展示引擎缓存开关、根目录与过期 TTL（`VLENY_TENSORRT_CACHE_DIR` 为相对路径时给出 warn，其余为 ok）；启用 `openvino` feature 时另以 `openvino` 检查注册插件并确认 OpenVINO CPU 设备可用（不可用时为 warn，引擎回退默认 CPU EP）。不创建服务实例、不绑定端口、不创建或改动端点文件与锁文件、不下载任何内容。

```bash
dlengine doctor
dlengine doctor --json --model /path/model.vlenym
```

| 选项 | 默认 | 说明 |
|---|---|---|
| `--json` | 关 | 输出 JSON：`ok` 与 `checks[]`（`name`、`status` = `ok`/`warn`/`fail`、`detail`，非 `ok` 时含 `advice`，部分检查含 `data`） |
| `-m`、`--model PATH` | – | 可选；额外校验该 `.vlenym` 模型包 |

- 默认文本输出：每项一行 `[status] name: detail`，非 `ok` 时附 `advice:`，末尾输出 `summary: N ok, N warn, N fail`。
- 退出码：0 无失败项（允许有警告，例如无 CUDA 设备）；1 存在失败项（参数/环境变量非法、ORT 无法加载、端点路径非法、单例锁被占用、模型包校验失败等）；2 参数错误。

**Deps 子命令**（运行时依赖源链接）：纯静态离线输出各运行时依赖的官方下载链接、版本要求、SHA-256（固定直链项）、所需文件、放置位置与环境变量，供用户自行下载或供其他软件作为辅助下载功能集成；不联网、不加载 ONNX Runtime、不探测本机缺失状态（缺失由 `doctor` 报告）。

```bash
dlengine deps
dlengine deps --json
```

| 选项 | 默认 | 说明 |
|---|---|---|
| `--json` | 关 | 输出 JSON：`onnx_runtime_version`、`openvino_ep_version`、`tensorrt_version` 与 `dependencies[]`（`id`、`name`、`platform`、`variants`、`required`、`fallback`、`provider` = `bundled`/`host`、`version`、`url`、`pinned`、`sha256`、`files`、`install`、`env`） |

- 条目覆盖 ONNX Runtime（CUDA 13/12 GPU 包、Windows/Linux CPU 包）、OpenVINO EP 插件、NVIDIA 驱动、CUDA Toolkit、cuDNN、TensorRT 与 VC++ 143 运行库；`variants` 取值 `cuda13`/`cuda12`/`tensorrt`/`openvino`/`all`，`required=false` 的条目缺失时按 `fallback` 回退。
- 默认文本输出逐项列出 `id [platform | variants | required/optional | bundled/host] name` 及 `version`、`url`、`sha256`、`files`、`install`、`env`；退出码恒为 0（仅写 stdout 失败时为 1）。

**Status 子命令**（查询运行中引擎状态）：读取端点描述符（路径规则与 server 一致：`--endpoint PATH` > `DEPLOY_CONFIG_PATH` > `VLENY_ENDPOINT_PATH` > 平台默认），通过明文 TCP 调用 `GetSystemInfo` 并输出引擎版本、协议版本、后端、设备、显存总量/已用、`supported_precisions` 以及各模型状态（含 `precision`）。只读查询，不新增 RPC、不监听端口、不改动端点文件。

```bash
dlengine status
dlengine status --json
dlengine status --endpoint /path/to/engine-endpoint.json
```

| 选项 | 默认 | 说明 |
|---|---|---|
| `--endpoint PATH` | 同 server 端点路径规则 | 必须为绝对路径，否则 exit 2 |
| `--json` | 关 | 输出结构化 JSON：`engine_version`、`protocol_version`、`min_protocol_version`、`max_protocol_version`、`backend`、`device`、`vram_total_bytes`、`vram_used_bytes`、`models`（`model_id`、`state`、`task_type`、`family`、`sha256`、`profile_version`、`vram_bytes`、仅出错时的 `last_error`） |

- 模型状态名：`loading`、`warming`、`ready`、`idle`、`error`、`unknown`；`last_error.reason` 为 `package` / `backend` / `unknown`。
- 连接与 RPC 超时均为 5 秒；仅支持明文 TCP，描述符要求 TLS 或使用 unix 传输时给出明确错误。
- 引擎未运行或无法连接时 stderr 输出 `dlengine: ...` 并以 exit 1 退出（端点文件不存在、描述符非法、连接失败、RPC 错误分别给出不同提示）。
- 退出码：0 查询成功；1 端点文件缺失/非法、连接失败、RPC 错误或输出写入失败；2 参数错误（含 `--endpoint`/环境变量端点路径非绝对路径）。

**Pack 子命令**（离线打包）：把一个本地 ONNX 模型打成规范的 `.vlenym` 包——`model.onnx` 以 ZSTD 压缩、`manifest.json` 原样存入。默认从 ONNX 元数据（`task`/`head`、`names`、`imgsz`、`kpt_shape`/`kpt_names`、Ultralytics 导出的 `description` 等）与图输入/输出形状推断并预设 manifest 字段，自动计算 `model.sha256`；在终端中运行时以预览展示每个字段及来源并询问确认，元数据缺失的字段会交互式询问；也可用选项直接覆盖。打包后用与 `LoadModel` 相同的 `load_package` 校验生成字节，确保产物可直接加载。完全离线，不加载 ONNX Runtime。

```bash
dlengine pack /path/model.onnx -o /path/model.vlenym
dlengine pack /path/model.onnx --non-interactive --manifest-out /path/manifest.json
dlengine pack /path/model.onnx --manifest /path/manifest.json -o /path/model.vlenym
```

| 选项 | 默认 | 说明 |
|---|---|---|
| `ONNX`（位置参数） | 必填 | 本地 ONNX 模型文件，嵌入为 `model.onnx`（≤4 GiB） |
| `-o`、`--output PATH` | `<onnx>.vlenym` | 输出 `.vlenym` 路径；不能与输入文件相同；先写临时文件再原子改名 |
| `--manifest PATH` | – | 使用已有 `manifest.json`（≤16 MiB）而不自动生成；`model.sha256` 必须等于 ONNX 实际 SHA-256；不能与生成类选项同用 |
| `--manifest-out PATH` | – | 将生成的 manifest 另存为 JSON 文件（与 `--manifest` 互斥） |
| `--family NAME` | 元数据或 `yolov8` | `yolov8` 或 `yolov11` |
| `--task TYPE` | 元数据或输出形状 | `classification`、`detection`、`segmentation`、`obb`、`pose` |
| `--profile-version VER` | `1.0` | Profile 版本，仅支持主版本 `1` |
| `--labels LIST` / `--labels-file PATH` | ONNX `names` 元数据 | 逗号分隔类别名，或每行一个类别名；数量须与输出形状一致的类别数相符 |
| `--keypoint-names LIST` | `kpt_names` 元数据或 COCO-17 / `keypoint_0..N-1` | 逗号分隔关键点名称，仅 pose 模型 |
| `--height N` / `--width N` | 输入形状或 `imgsz` 元数据 | 输入尺寸（非分类须为 32 的倍数）；须与静态输入形状一致 |
| `--color-format FMT` | `RGB` | `RGB` 或 `BGR` |
| `--detections-output NAME` | 按输出形状匹配 | 检测/姿态输出张量名（segmentation 时为 detections 输出） |
| `--prototypes-output NAME` | 按输出形状匹配 | segmentation 的 prototypes 输出张量名 |
| `--scores-output NAME` | 按输出形状匹配 | classification 的 scores 输出张量名 |
| `--params JSON` | 无（Profile 默认） | `inference.params` 覆盖项 JSON 对象，如 `'{"conf_threshold":0.25}'` |
| `-i`、`--interactive` / `--non-interactive` | 仅 stdin 为终端时交互 | 强制开启/关闭交互询问；非交互时缺字段直接报错 |

- 无元数据的 ONNX 仍可从图形状与默认值推断；仅在字段确实无法确定（如类别名）且非交互时报错。
- 成功时 stdout 输出生成文件路径、字节数与 `model.onnx` SHA-256；失败时 stderr 输出 `dlengine: <原因>`（manifest 非法、SHA-256 不一致、包校验失败、IO 失败等）。
- 退出码：0 打包成功；1 校验/IO 失败或用户中止；2 参数错误。

### 环境变量

| 变量 | 默认 / 取值 | 说明 |
|---|---|---|
| `DEPLOY_CONFIG_PATH` | – | 部署配置指定端点路径；优先级高于 `VLENY_ENDPOINT_PATH`，必须为绝对路径，空串同样报错 exit 2 |
| `VLENY_ENDPOINT_PATH` | Windows `%LOCALAPPDATA%\vleny\engine-endpoint.json`（否则 `temp_dir()/vleny/engine-endpoint.json`）；Unix `$XDG_RUNTIME_DIR/vleny/engine-endpoint.json`（非空），否则 `/tmp/vleny-<uid>/engine-endpoint.json` | `--endpoint` 未指定时使用；必须为绝对路径，空串同样报错 exit 2 |
| `VLENY_ENGINE_STATE_DIR` | Windows `%LOCALAPPDATA%\vleny\dlengine`；否则 `$XDG_STATE_HOME/vleny/dlengine`；否则 `$HOME/.local/state/vleny/dlengine`；否则 `temp_dir()/vleny-dlengine` | 模型持久化目录，模型置于其下 `models/`；同一目录同时只允许一个实例 |
| `VLENY_MAX_RESIDENT_MODELS` | `0`（不限） | `READY` 模型数量上限；`0` 表示不限，解析失败按 0 |
| `VLENY_MODEL_REPLICAS` | `2` | 单模型会话副本上限；解析失败或 0 按 2 |
| `VLENY_REPLICA_IDLE_TTL_MS` | `60000` | 非主副本空闲存活时间（毫秒），超时后自动释放；`0` 禁用，解析失败按 60000 |
| `VLENY_VRAM_BUDGET_FRACTION` | `0.85` | 每张卡显存预算占驱动查询总显存的比例，取值 `(0,1]`；解析失败按 0.85 |
| `VLENY_CPU_THREADS` | CPU 核数 | CPU 会话共享全局线程池的 intra-op 线程数；开启 `openvino` feature 时同时作为每个 OpenVINO 会话的 `INFERENCE_NUM_THREADS`；解析失败或 0 按核数 |
| `VLENY_PREPROCESS_THREADS` | `min(CPU 核数, 4)` | 单请求内并行预处理/后处理的线程数上限（实际取 `min(该项, 请求项数)`）；解析失败或 0 按默认；进程启动后首次使用时解析并缓存 |
| `VLENY_SHUTDOWN_GRACE_MS` | `5000` | 优雅退出时等待在途工作完成的最长时间（毫秒）；解析失败按 5000 |
| `VLENY_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS` | `30000` | `LoadModel`/`InspectModel` 分块上传相邻分块间的空闲超时（毫秒），超时返回 `ENGINE_UNAVAILABLE` 并释放已缓冲载荷；`0` 禁用空闲超时（仍遵守 `grpc-timeout`），解析失败按 30000 |
| `VLENY_TENSOR_SCRATCH_MAX_BYTES` | `67108864`（64 MiB） | 每个副本复用的推理输入张量缓冲上限（字节），同时限制 GPU 预处理的设备暂存总容量（计入 GPU 副本显存估算）；CPU 路径超过上限的请求改为一次性分配，GPU 预处理超过上限的请求回退 CPU 路径；`0` 禁用复用并禁用 CUDA 预处理，解析失败按 64 MiB |
| `VLENY_INFERENCE_BUDGET_BYTES` | `1073741824`（1 GiB） | 并发推理输入张量缓冲的进程级预算（字节）；超限时请求排队等待，等待受取消、`grpc-timeout` 与关停宽限约束；单次缓冲申请（分窗时为最大窗口）超过预算返回 `ENGINE_UNAVAILABLE`；`0` 表示不限，解析失败按 1 GiB；进程启动后首次使用时解析并缓存 |
| `VLENY_DECODE_BUDGET_BYTES` | `536870912`（512 MiB） | 图像解码缓冲的进程级预算（字节）；解码像素在排队、合批期间仍占用额度，释放后归还。超限时解码立即返回 `PAYLOAD_TOO_LARGE`；`0` 表示不限，解析失败按 512 MiB；进程启动后首次使用时解析并缓存 |
| `VLENY_BATCH_MAX_ITEMS` | `64` | 跨请求动态合批时单批合并的最大项数；`0` 禁用跨请求合批，解析失败按 64；进程启动时（创建引擎时）解析并缓存 |
| `VLENY_MODEL_SELF_HEAL` | `0` | 设为 `1` 开启模型级自愈（`Backend` 类终态失败后后台自动重载）；未设或其它值按关闭；进程启动时（创建引擎时）解析并缓存 |
| `VLENY_MODEL_SELF_HEAL_MAX_RETRIES` | `1` | 单个模型最多自动重载次数；`0` 表示不重试，解析失败按 1；进程启动时（创建引擎时）解析并缓存 |
| `VLENY_ORT_DYLIB_PATH`、`ORT_DYLIB_PATH` | – | ONNX Runtime 库路径；非空时优先，`VLENY_` 优先于 `ORT_DYLIB_PATH` |
| `VLENY_ORT_DYLIB_SEARCH_PATH` | – | ONNX Runtime 库搜索目录（可用系统路径分隔符列多个）；按顺序取首个含库文件的目录，优先级低于直接路径、高于 exe 同目录与系统搜索顺序 |
| `VLENY_CUDA_PREPROCESS` | `1`（开启） | 设为 `0` 禁用 CUDA 预处理（GPU 会话仍创建，预处理走 CPU 路径且不告警）；其他取值或解析失败按开启 |
| `VLENY_CUDA_HOME`、`CUDA_HOME`、`CUDA_PATH`、`CUDAToolkit_ROOT` | – | CUDA Toolkit 根目录；按此顺序取首个非空值，把运行时目录前置到 `PATH`；均未设置时依赖系统 `PATH` |
| `VLENY_CUDNN_HOME`、`CUDNN_HOME`、`CUDNN_PATH`、`CUDNN_ROOT` | – | cuDNN 根目录；按此顺序取首个非空值，把运行时目录前置到 `PATH`；均未设置时依赖系统 `PATH` |
| `VLENY_TENSORRT_HOME`、`TENSORRT_HOME` | – | TensorRT 根目录或含 `nvinfer_10.dll` 的 `lib` 目录（仅启用 `tensorrt` feature 的构建读取）；按此顺序取首个非空值，把运行时目录前置到 `PATH`；均未设置时依赖系统 `PATH` |
| `VLENY_TENSORRT_CACHE` | `1`（开启） | TensorRT engine cache 开关（仅 `tensorrt` feature 构建读取）；`0` 关闭，其他取值或解析失败按开启 |
| `VLENY_TENSORRT_CACHE_DIR` | `<state_dir>/tensorrt-cache` | TensorRT engine cache 根目录（仅 `tensorrt` feature 构建读取）；非空绝对路径时整体覆盖，实际缓存目录为 `<根目录>/<model.sha256>/`；相对路径被忽略并回退默认目录（stderr 告警一次） |
| `VLENY_TENSORRT_CACHE_TTL_MS` | `604800000`（7 天） | 未登记模型（不再使用的摘要）的 TensorRT 缓存目录过期时间（毫秒，按目录 mtime 判定）；`0` 禁用自动清理，解析失败按 7 天（仅 `tensorrt` feature 构建读取） |
| `VLENY_OPENVINO_HOME`、`OPENVINO_HOME` | – | OpenVINO EP 插件与运行时文件所在目录，或直接指向插件库文件（仅启用 `openvino` feature 的构建读取）；按此顺序取首个非空值，未设置或其中不含插件时回退 exe 同目录 |
| `VLENY_ORT_CUDA` | `13` | `just build`/`package`/`run` 默认使用的 ORT CUDA 变体，取值 `12` 或 `13` |
| `VLENY_ORT_CACHE` | `~/.cache/dlengine/ort` | `just` 下载并校验 ORT 包的共享缓存目录 |
| `VLENY_OPENVINO_CACHE` | `~/.cache/dlengine/openvino` | `just` 下载并校验 OpenVINO EP 插件 NuGet 包的共享缓存目录（按插件版本分目录） |
| `VLENY_LOG_FORMAT` | 未设置（文本） | 仅 server 进程运行日志生效；精确值 `json` 时每行输出一个 JSON 对象，未设置、空串或其他值按文本 `dlengine: <message>` 输出；子命令与 exit 2 参数错误始终为纯文本 |
| `VLENY_RUST_LOG`、`RUST_LOG` | `dlengine=info` | 运行日志级别/过滤（tracing `EnvFilter` 语法）；`VLENY_RUST_LOG` 非空优先，其次 `RUST_LOG`，均为空时用默认 `dlengine=info`；非法指令被忽略并在 stderr 提示 |

### 网络与访问边界

- 仅监听 loopback 明文 TCP（`127.0.0.1` 或 `::1`）；非回环地址拒绝启动（exit 1）；不支持 TLS。
- `RegisterShmPool` 与 shm 载荷仅接受回环连接。`RegisterShmPool` 由运行时传输层调用，业务调用方不得直接调用。

## 系统信息与上限

### `GetSystemInfo`

- 同机运行时可选调用；跨机运行时必须在每个新建或显式重建的 gRPC channel 上先调用 `GetSystemInfo` 并按协议校验（协议版本区间、固定上限、`supported_image_formats`、`supported_profiles`、默认域 opset 区间、`supported_precisions` 与 `models[].precision`），通过后才可发送首个业务 RPC（含 `InspectModel`、`LoadModel` 等控制面调用）；查询失败或响应不合规时向调用方报告错误，不得绕过校验。引擎侧无请求字段，只读返回诊断与能力信息。
- 固定字段：`backend="ONNX Runtime"`、`protocol_version="1.0"`、`min_protocol_version="1.0"`、`max_protocol_version="1.0"`、`engine_version="dlengine-0.1.0"`。
- `supported_profiles`：列出引擎支持的全部 `SupportedProfile`（`family`、`task_type`、`profile_major`），非空且三元组无重复；`min_onnx_opset=1`、`max_onnx_opset=21` 声明默认域 opset 闭区间；`supported_precisions` 声明当前可执行的输入输出精度（当前为 `PRECISION_FLOAT32`、`PRECISION_FLOAT16`，非空、无重复、不含 `PRECISION_UNSPECIFIED` 且必须包含 `PRECISION_FLOAT32`）。调用方在协议版本区间校验之前核对：`supported_profiles` 不合规指向 `supported_profiles`，`min_onnx_opset` / `max_onnx_opset` 缺失、非正或 `min > max` 分别指向 `min_onnx_opset` / `max_onnx_opset`，`supported_precisions` 不合规指向 `supported_precisions`；`models` 缺失或空数组合法，非数组指向 `models`，某项 `precision` 缺失、非法或与模型包精度不一致指向 `models[i].precision`。
- `models[].precision`：由 ONNX 图输入与必需输出张量 dtype 确定的模型精度（`PRECISION_FLOAT32` / `PRECISION_FLOAT16`），登记时固化，终态错误模型同样返回。
- `device` / `vram_total_bytes`：`auto`/`cuda` 且尚无模型就绪时为 `CPU`、`0`；模型就绪后刷新为最近一次加载的实际设备（Windows 为 `<显卡名> (CUDA:N)` 与驱动查询到的显存总量；非 Windows 为 `CUDA:N`、0）。
- `vram_used_bytes`：各 `READY` 模型每副本估算显存之和（`vram_bytes × 副本数`；CPU 模型计 0）；`models[].vram_bytes` 为该模型全部副本的估算值之和。
- `limits`：见下表。

### 协议上限（`limits`）

| 字段 | 值 |
|---|---|
| `max_items` | 64 |
| `max_model_id_bytes` / `max_request_id_bytes` | 256（`collection_id` 同为 256） |
| `max_package_chunk_bytes` | 1,048,576（1 MiB） |
| `max_item_payload_bytes` | 134,217,728（128 MiB） |
| `max_total_payload_bytes` | 536,870,912（512 MiB） |
| `max_inline_payload_bytes` | 134,217,728（128 MiB） |
| `max_message_bytes` / 响应上限 | 135,266,304（约 129 MiB） |

### 其他实现上限

- 宽高 1–65536；包总大小（路径读取或分块流累计）≤4 GiB；`model.onnx` 解压后 ≤4 GiB。
- 整请求总载荷（pixels+shm+encoded）≤512 MiB、内联载荷（pixels+encoded）≤128 MiB、编码图像解码后总量 ≤512 MiB，超限 `PAYLOAD_TOO_LARGE`。
- 单集合 4096、全局 pending 4096、全局结果 512 MiB、待执行快照载荷 512 MiB、最多 4096 个集合。
- shm 会话最多 64 个；集合与 shm 会话空闲过期各 600 秒。

## 错误与排查

### 退出码

| 码 | 场景 |
|---|---|
| 0 | `--help`/`--version`；server Ctrl-C / SIGTERM 优雅退出（删除端点文件）；`predict` 成功；`inspect` 校验通过；`doctor` 无失败项；`deps` 输出成功；`status` 查询成功；`pack` 打包成功 |
| 2 | 参数/设备非法（clap 解析错误、`--listen`/`--port` 取值非法）；端点路径非绝对路径（server 与 `status` 均适用，stderr `dlengine: ...`） |
| 1 | `predict` 的模型/图像/推理错误；`inspect` 校验失败；`doctor` 发现失败项；`status` 端点缺失/连接或 RPC 失败；`pack` 校验或写入失败；绑定失败 `cannot bind ...`；非回环拒绝 `refusing to listen on non-loopback address ...`；端点发布失败；单实例锁被占用；服务错误 |

### 错误码与 gRPC 状态

非流式 RPC 的业务错误放在 gRPC 状态的 `details`（`dl.engine.v1.EngineError`）；`InferStream` 帧错误与 `Collect` 终态错误帧放在 `InferResponse.error`。

| ErrorCode | gRPC 状态 | 常见触发 |
|---|---|---|
| `MODEL_NOT_LOADED` | `FAILED_PRECONDITION` | 推理引用了未登记的 `model_id` |
| `SHA256_MISMATCH` | `FAILED_PRECONDITION` | 请求 `sha256` 与登记值不符 |
| `MODEL_FAILED` | `FAILED_PRECONDITION` | 模型处于终态错误（加载/预热确定性失败，含 ORT 库无法加载） |
| `MODEL_ID_CONFLICT` | `ALREADY_EXISTS` | 同 `model_id` 但 sha256 或 manifest 语义不同 |
| `COLLECTION_CONFLICT` | `ALREADY_EXISTS` | 集合已 sealed/consumed 或并发 `Collect` |
| `UNKNOWN_PROFILE` | `NOT_FOUND` | 不支持的 family/task 或 `profile_version` 主版本非 1 |
| `UNSUPPORTED_PROFILE` | `FAILED_PRECONDITION` | Profile 已发布但引擎 `supported_profiles` 未声明支持该 `family × task_type × profile_major`（`LoadModel` 与 `InspectModel`） |
| `UNSUPPORTED_OPSET` | `FAILED_PRECONDITION` | 默认域 opset 落在引擎声明区间 `[min_onnx_opset, max_onnx_opset]` 之外（`LoadModel`） |
| `UNSUPPORTED_PRECISION` | `FAILED_PRECONDITION` | 模型精度不在引擎 `supported_precisions` 中（`LoadModel`，`model.onnx`） |
| `COLLECTION_NOT_FOUND` | `NOT_FOUND` | `Collect` 的集合不存在或已过期 |
| `PACKAGE_INVALID` | `INVALID_ARGUMENT` | 包结构/manifest/图校验失败 |
| `INPUT_MISMATCH` | `INVALID_ARGUMENT` | 帧尺寸/stride/颜色/载荷长度/shm 引用不合法 |
| `BAD_INPUT` | `INVALID_ARGUMENT` | 字段缺失或超限、参数非法、`input_size` 非法（单边为 0、静态包非默认尺寸、动态包越界或不对齐，无 `item_index`）、`items` 不在 1–64 |
| `PAYLOAD_TOO_LARGE` | `RESOURCE_EXHAUSTED` | 单项/内联/总载荷/解码后字节超限 |
| `RESPONSE_TOO_LARGE` | `RESOURCE_EXHAUSTED` | 完整推理成功响应超过单条响应上限（无 `item_index`，不可重试） |
| `UNSUPPORTED_INPUT_SIZE` | `FAILED_PRECONDITION` | 有效尺寸合法但当前部署确定无法按该尺寸执行（如单图张量超过 512 MiB 或尺寸溢出；无 `item_index`，不可重试） |
| `ENGINE_UNAVAILABLE` | `UNAVAILABLE` | 无可淘汰模型、shm 槽位占用、集合容量或结果容量超限、运行时推理失败、张量内存等资源暂时不足（无 `item_index`）、分块上传空闲超时或请求截止时间到达 |

### stderr 速查

- `dlengine: CUDA unavailable (...); model <model_id> (precision float32/float16) falling back to CPU (actual device: CPU)` / `dlengine: CUDA device cuda:N failed (...); model ... falling back to CPU (actual device: CPU)`：CUDA 不可用，已用 CPU 重建会话（含模型 ID、模型精度与实际设备）。
- `dlengine: CUDA preprocessing unavailable (...); falling back to CPU`：CUDA 预处理初始化失败或运行期内核/驱动/绑定/推理执行失败，该副本改用 CPU 预处理（只有初始化失败或首次运行失败时告警一次；会话设备与模型状态不变）。
- `dlengine: TensorRT unavailable (...); falling back to CUDA`：启用 `tensorrt` feature 后 TensorRT EP 不可用，改用纯 CUDA 会话重试；若 CUDA 也失败，回退链不变。
- `dlengine: creating TensorRT session for model ... (sha256 ..., precision ..., engine cache ...)` / `dlengine: creating TensorRT session for model ... (sha256 ..., precision ..., no engine cache)`：TensorRT 会话创建前日志；前者含缓存目录，后者用于动态形状图或缓存关闭/目录不可创建。
- `dlengine: TensorRT engine cache hit for model ... (sha256 ..., precision ..., engine cache ..., N ms)` / `... TensorRT engine cache built ...` / `... TensorRT engine cache empty ...`：TensorRT 会话创建后日志，判定本次复用已有缓存（`hit`）、新建/重新编译（`built`）或未产生缓存文件（`empty`），含耗时。
- `dlengine: TensorRT session created for model ... (sha256 ..., precision ..., no engine cache, N ms)`：未启用/不适用 engine cache 的 TensorRT 会话创建耗时。
- `dlengine: VLENY_TENSORRT_CACHE_DIR=... is not an absolute path; ignoring it; using ...` / `dlengine: cannot create TensorRT engine cache directory ...` / `dlengine: cannot remove TensorRT engine cache ...` / `dlengine: cannot delete TensorRT engine cache ...`：缓存配置与清理异常（非致命，仅告警）。
- `dlengine: OpenVINO unavailable (...); falling back to CPU`：启用 `openvino` feature 后 OpenVINO 插件 EP 不可用（缺插件文件或 Windows 运行时 manifest、注册失败、无可用的 Intel CPU 设备、会话创建失败或未分配到任何图节点），改用默认 CPU EP。
- `dlengine: OpenVINO session created (<N> threads, <M> ms)`：OpenVINO CPU 会话创建成功，含 OpenVINO 线程数与耗时。
- `dlengine: could not verify OpenVINO EP graph assignment (...); assuming OpenVINO`：图分配核对 API 不可用或无子图信息，按 OpenVINO 处理。
- `dlengine: CUDA device cuda:N failed (...); trying another device`：多卡列表中该卡创建会话失败，继续尝试其余候选卡。
- `dlengine: no CUDA device can hold model ... (precision ...); falling back to CPU (actual device: CPU)`：候选卡显存预算或空闲显存不足，回退 CPU。
- `dlengine: cannot add replica for model ...`：并发扩容副本失败（如 OOM），已有副本继续服务。
- `dlengine: panic during <stage> for model ... (request ...): ...`：预处理/推理/后处理/请求阶段发生 panic；`stage` 为 `preprocess`、`infer`、`postprocess` 或 `request`。
- `dlengine: discarded unhealthy replica for model ...`：推理 panic 后丢弃不可用副本并重建。
- `dlengine: cross-request batch for model ...`：跨请求动态合批执行，含模型、合并的请求数与项数。
- `dlengine: recovered poisoned mutex ...` / `dlengine: recovered poisoned rwlock ...` / `dlengine: recovered poisoned residency lock`：panic 导致锁中毒，已记录并恢复。
- `dlengine: model <model_id> entered terminal backend error (...); self-heal will try reload N of M in D ms`：已开启自愈，模型进入 `Backend` 终态错误，将在 D 毫秒后进行第 N 次自动重载（共 M 次）。
- `dlengine: model <model_id> self-heal attempt N of M failed: ...; next retry N+1 of M in D ms`：第 N 次自动重载失败，D 毫秒后重试（指数退避，上限 60s）。
- `dlengine: model <model_id> self-heal succeeded after N attempt(s) (state READY)`：自动重载成功，模型回到 `READY`，持久化终态错误已清除。
- `dlengine: model <model_id> self-heal exhausted after N attempt(s): ...; giving up (terminal MODEL_FAILED)`：自动重载次数耗尽，模型保持终态 `MODEL_FAILED` 等待人工处理。
- `dlengine: another dlengine instance is already using state directory ...` / `... already using endpoint ...`：单实例锁被占用（exit 1），消息含现有实例的 pid、端点路径与监听地址。
- `Failed to load ONNX Runtime from \`{path}\`: ...`：ORT 动态库缺失或不可加载，出现在模型失败原因中（`MODEL_FAILED`）。
- `model.sha256 mismatch on load`：持久化副本被改动，模型进入终态错误。

### 日志

- 默认（未设置 `VLENY_LOG_FORMAT` 或取值非 `json`）输出保持不变：每行 `dlengine: <message>`，与旧有 stderr 文本逐字一致；结构化字段值不另列在文本中（消息文本已包含关键信息）。`VLENY_LOG_FORMAT=json` 时每行一个 JSON 对象（stderr），外层固定字段为 `timestamp`（UTC RFC3339，微秒精度）、`level`（`INFO`/`WARN`/`ERROR`）、`fields`、`target`；消息位于 `fields.message`，其余结构化字段同层。不适用字段省略；耗时字段为 JSON 数字（纳秒），`outcome`/`error_code` 等为字符串。
- 过滤器：`VLENY_RUST_LOG` 非空时优先于 `RUST_LOG`，两者皆为空时默认 `dlengine=info`；显式设置后替换默认过滤器（例如 `RUST_LOG=dlengine=debug` 或 `RUST_LOG=warn`）。非法指令被忽略并在 stderr 输出提示；运行时只监听本机回环地址，不新增任何端点。
- 推理事件：每个被接受的推理请求（`Infer`、`InferStream`、`Submit`/`Collect`）只输出一条终止事件，target 为 `dlengine::inference`。成功（`INFO`，`outcome="ok"`）带 `model_id`、`request_id`、`wait_ns`、`preprocess_ns`、`infer_ns`、`postprocess_ns`、`total_ns`；失败（`WARN`，`outcome="error"`）带 `model_id`、`request_id`、`error_code`（无引擎错误码时省略）；panic（`ERROR`，target 为 `dlengine::panic`）带 `model_id`、`request_id`、`stage`、`outcome="panic"`、`error_code="ENGINE_UNAVAILABLE"`，同一请求不再重复输出终止失败事件。`Infer`/`InferStream` 中模型未登记、空或重复 `request_id`、并发容量不足等拒绝也各输出一条失败事件；`Submit` 在受理前的校验错误与幂等重复提交不记录。
- 系统事件：模型生命周期 target 为 `dlengine::model`（登记、恢复、加载成功/失败、淘汰、卸载、自愈计划/尝试/成功/耗尽），副本扩容为 `dlengine::replica`，TensorRT 会话创建与 engine cache 判定（`dlengine::runtime`）及缓存清理异常（`dlengine::tensorrt_cache`）同样结构化；既有告警（CUDA/TensorRT/OpenVINO 回退、副本扩容失败、锁中毒等）保留原消息文本并附带字段（如 `model_id`、`precision`、`device`、`device_ordinal`、`is_cuda`、`replicas`、`replicas_remaining`、`vram_bytes`、`error`、`sha256`、`retry_ms`、`stage`、`lock`、`type_name`、`reason`、`tensorrt_error`、`openvino_error`、`openvino_threads`、`driver_error`、`requests`、`items`、`address`、`endpoint`、`engine_cache`、`cache_outcome`、`cache_dir`、`elapsed_ms`、`attempt`、`max_attempts`、`next_attempt`、`attempts` 等，按事件适用）。
- 示例（成功推理，JSON 模式）：

```json
{"timestamp":"2026-01-01T00:00:00.000000Z","level":"INFO","fields":{"message":"inference completed for model `det` (request `req-1`): total_ns=41234567 wait_ns=0 preprocess_ns=1200000 infer_ns=39500000 postprocess_ns=534567","model_id":"det","request_id":"req-1","outcome":"ok","wait_ns":0,"preprocess_ns":1200000,"infer_ns":39500000,"postprocess_ns":534567,"total_ns":41234567},"target":"dlengine::inference"}
```

- 子命令（`predict`、`inspect`、`doctor`、`deps`、`status`、`pack`）与 exit 2 参数/端点路径错误仍使用纯文本 stderr 输出；`predict` 不初始化日志订阅器，引擎内部日志不输出到 stderr。server 启动时初始化订阅器，重复调用不会 panic；库函数在未安装订阅器时不输出也不 panic。

## 部署（Windows）

`just package [12|13] [0|1]` 产出默认版与 TensorRT 版两个包：`dist/dlengine-<版本>-windows-x64-cuda<N>.zip` 与 `dist/dlengine-<版本>-windows-x64-cuda<N>-tensorrt.zip`，解压即用，包内已含 ONNX Runtime DLL；`just package-openvino [0|1]` 产出 OpenVINO CPU 版包 `dist/dlengine-<版本>-windows-x64-openvino.zip`，包内已含 CPU 版 ONNX Runtime 库与 OpenVINO EP 插件运行时（CPU 子集）。

- 参数：默认 CUDA 13（`VLENY_ORT_CUDA` 覆盖），传 `12` 编 CUDA 12 变体；`package-openvino` 只有 `vc` 参数；`vc` 默认 `0`，传 `1` 时各包都附带 VC++ 运行库。

### 依赖版本

| 依赖 | 版本 / 要求 |
|---|---|
| Rust | 1.92+（edition 2021） |
| `ort` | `=2.0.0-rc.15`（`load-dynamic`、`api-24`，要求 ONNX Runtime 1.24+） |
| ONNX Runtime | 固定 1.32.0，官方 GPU 包下载后校验 SHA-256，DLL 随包放在 exe 同目录 |
| NVIDIA 驱动 | 支持所用 CUDA 大版本的驱动；GPU 预处理使用其 `nvcuda.dll` 驱动 API 加载并 JIT 内嵌 PTX，无额外运行时文件或构建期依赖 |
| CUDA | CUDA 13 包需 13.0+，CUDA 12 包需 12.8+；大版本须与 ORT GPU 包一致 |
| cuDNN | 9.x（provider 链接 `cudnn64_9.dll`） |
| TensorRT | 10.14.1.48（ORT 1.32.0 Windows 构建版本）；CUDA 13 × TensorRT 用 `TensorRT-10.14.1.48.Windows.win10.cuda-13.0`，CUDA 12 × TensorRT 用 `TensorRT-10.14.1.48.Windows.win10.cuda-12.9`；需提供 `nvinfer_10.dll`、`nvonnxparser_10.dll`（`nvinfer_plugin_10.dll` 为可选插件库） |
| OpenVINO EP 插件 | 固定 1.9.0（`Intel.ML.OnnxRuntime.EP.OpenVINO` NuGet 包），下载后校验 SHA-256，CPU 子集随 OpenVINO 版放在 exe 同目录；通过 ONNX Runtime 插件 EP 接口（`ort` 的 `api-22`+）加载，仅匹配 Intel CPU |
| VC++ | 143 运行库；默认要求宿主机安装，`vc=1` 随包附带 |

### 环境配置

- TensorRT（仅 TensorRT 版生效）：建议将解压目录或其 `lib` 目录设为 `VLENY_TENSORRT_HOME`（回退 `TENSORRT_HOME`）；未设置时依赖系统 `PATH`。
- TensorRT engine cache（仅 TensorRT 版生效）：默认开启，缓存位于 `<state_dir>/tensorrt-cache/<model.sha256>/`，随 `VLENY_ENGINE_STATE_DIR` 一起管理；可用 `VLENY_TENSORRT_CACHE_DIR`（绝对路径）改放到独立磁盘，`VLENY_TENSORRT_CACHE=0` 关闭，`VLENY_TENSORRT_CACHE_TTL_MS` 调整未登记模型缓存的保留时间（默认 7 天，`0` 禁用清理）。缓存只保存在本机磁盘，不触发任何下载；同一缓存根目录不应被多个实例共用。
- OpenVINO（仅 OpenVINO 版生效）：插件与运行时文件随包放在 exe 同目录，默认无需设置；也可用 `VLENY_OPENVINO_HOME`（回退 `OPENVINO_HOME`）指向这些文件所在目录或插件库本身。线程数随 `VLENY_CPU_THREADS`（默认 CPU 核数），每个副本各占一组 OpenVINO 线程。
- CUDA / cuDNN：`VLENY_CUDA_HOME`（回退 `CUDA_HOME` / `CUDA_PATH` / `CUDAToolkit_ROOT`）与 `VLENY_CUDNN_HOME`（回退 `CUDNN_HOME` / `CUDNN_PATH` / `CUDNN_ROOT`）。
- 启动时自动把上述根目录下的运行时目录前置到 `PATH`；未设置时依赖系统 `PATH`。ORT DLL 按 `VLENY_ORT_DYLIB_PATH` → `ORT_DYLIB_PATH` → `VLENY_ORT_DYLIB_SEARCH_PATH` → exe 同目录 → 系统路径查找，默认包无需设置。

### 包内容与回退

- 包内容：`dlengine.exe`（默认版不含 TensorRT EP；TensorRT 版以 `--features tensorrt` 编译；OpenVINO 版以 `--features openvino` 编译）；默认版含 `onnxruntime.dll`、`onnxruntime_providers_shared.dll`、`onnxruntime_providers_cuda.dll`，TensorRT 版另含 `onnxruntime_providers_tensorrt.dll`（TensorRT 版共四个 DLL，均取自同一官方 ORT GPU 包 `lib/`）；OpenVINO 版含 CPU 包的 `onnxruntime.dll`、`onnxruntime_providers_shared.dll`，以及 OpenVINO EP 插件 CPU 子集（`onnxruntime_providers_openvino_plugin.dll`、`openvino.dll`、`openvino_onnx_frontend.dll`、`openvino_ir_frontend.dll`、`openvino_intel_cpu_plugin.dll`、`openvino_auto_plugin.dll`、`openvino_auto_batch_plugin.dll`、`openvino_hetero_plugin.dll`、`tbb12.dll`、`tbbbind_2_5.dll`、`tbbmalloc.dll`、`tbbmalloc_proxy.dll`，均取自同一官方 NuGet 包，不含 GPU/NPU 插件），并附按已打包 DLL 重新生成的 `openvino_runtime.manifest`（Windows SxS 私有程序集清单，只列出随包 DLL；原包清单含 GPU/NPU DLL，缺文件会导致 SxS 激活失败）与 `third-party-programs.txt`；`vc=1` 时各包另含 `msvcp140.dll`、`msvcp140_1.dll`、`vcruntime140.dll`、`vcruntime140_1.dll`（取自本机 Visual Studio `VC/Redist`）。
- 回退由引擎完成：TensorRT 会话创建失败时 stderr 记 `TensorRT unavailable`，改用纯 CUDA 会话；engine cache 命中或新建失败时同样回退纯 CUDA，不额外清空缓存重试；CUDA 会话创建或 EP 图分配核对失败则尝试其余候选卡并最终回退 CPU（不依赖 ONNX Runtime 自动切换）；OpenVINO 版 CPU 会话创建失败或未分配到图节点时 stderr 记 `OpenVINO unavailable`，改用默认 CPU EP；会话预热失败使模型进入终态 `MODEL_FAILED`（`Backend`），不回退 CPU。
- 无 NVIDIA GPU 的机器无需 CUDA/cuDNN/TensorRT，`auto` 自动回退 CPU；默认 CPU 路径只需 `onnxruntime.dll`，OpenVINO 版还需插件及同目录的 OpenVINO 运行时文件与 `openvino_runtime.manifest`。
- GPU 预处理不需要随包附带额外文件：PTX 已内嵌在 `dlengine.exe` 中，仅依赖 NVIDIA 驱动；驱动不支持（旧架构或缺少所需符号）时 stderr 告警并回退 CPU 预处理。
- `just release [0|1]` 打包 CUDA 13/12 × 默认/TensorRT 共四个变体与 OpenVINO 变体共五个包、生成 `SHA256SUMS` 并上传到 `v<版本>` 的 GitHub 草稿 Release；推送 `v*` tag 时 `.github/workflows/release.yml` 自动完成同样流程并发布。

## 开发

- Rust 工具链（edition 2021，MSRV 1.92，由 `ort` 依赖决定）与 [just](https://github.com/casey/just)。
- `just build` / `just run` / `just package` 只在首次需要某个 CUDA 变体时下载 ONNX Runtime GPU 包，校验后解压到本地共享缓存 `~/.cache/dlengine/ort/`（可用 `VLENY_ORT_CACHE` 覆盖）并记录四个 DLL（含 `onnxruntime_providers_tensorrt.dll`）的 SHA-256（`SHA256SUMS`）；之后每次构建都会校验缓存与 exe 同目录的 DLL，缺失或被改动时从缓存重新暂存，缓存本身校验失败（含缺少 TensorRT provider 的旧缓存）才重新下载。`just clean` 与切换 worktree 直接复用缓存，不会重复下载。
- `just build` / `just package-openvino` 还会在首次需要时下载并校验 OpenVINO EP 插件 NuGet 包到 `~/.cache/dlengine/openvino/<插件版本>/`（可用 `VLENY_OPENVINO_CACHE` 覆盖），只暂存 CPU 子集并按实际打包的 DLL 重新生成 `openvino_runtime.manifest`，同样记录 `SHA256SUMS` 并在每次构建时校验缓存与目标目录。OpenVINO 暂存脚本目前只在 Windows 上支持。
- 需要真实 ONNX Runtime 的测试（`e2e_grpc`、`dynamic_batch`）在找不到本地 ORT 库时跳过；`just _ort_cpu target/ort-cpu` 会按同一方式获取固定版本的 CPU 包到 `~/.cache/dlengine/ort/cpu-<版本>/` 并输出库路径，CI 在 Linux/Windows 用 GitHub Actions 缓存该 CPU 包后以 `VLENY_ORT_DYLIB_PATH` 运行全部测试；CI 另以 `--features tensorrt` 与 `--features openvino` 运行 clippy 校验可选 feature 可编译。

| 命令 | 作用 |
|---|---|
| `just check` | `cargo check --all-targets --locked` |
| `just test` | `cargo test --locked` |
| `just build [12\|13]` | 编译 release 的默认版、TensorRT 版与 OpenVINO 版（`dlengine[.exe]`、`dlengine-tensorrt[.exe]`、`dlengine-openvino[.exe]`），并把对应 CUDA 变体的 ORT DLL 与 OpenVINO 运行时文件放到 exe 同目录 |
| `just run [参数...]` | 编译并启动 debug 版，参数原样传给 `dlengine` |
| `just package [12\|13] [0\|1]` | 打包 `dist/*.zip`（默认版与 TensorRT 版，含 ONNX Runtime；`vc=1` 时附带 VC++ 运行库） |
| `just package-openvino [0\|1]` | 打包 `dist/dlengine-<版本>-windows-x64-openvino.zip`（OpenVINO CPU 版，含 ONNX Runtime CPU 库与 OpenVINO EP 插件 CPU 子集；`vc=1` 时附带 VC++ 运行库） |
| `just release [0\|1]` | 打包五个变体并上传到 GitHub 草稿 Release |
| `just clean` | 删除 `target/` 与 `dist/` |

