# dlengine

dlengine 是 Vleny 深度学习推理规范（[vleny/dl-specifications](https://github.com/vleny/dl-specifications)）的引擎实现。它以独立进程运行，通过 gRPC 向同机调用方提供模型生命周期管理与结构化推理服务：调用方只声明模型意图并提交图像，加载、预热、预处理、推理、解码与坐标还原全部由引擎完成。

## 快速开始

```bash
cargo build --release
./target/release/dlengine --listen 127.0.0.1:0 --endpoint /absolute/path/engine-endpoint.json
```

进程就绪后发布 `engine-endpoint.json`，声明协议包 `dl.engine.v1`、传输方式与地址；退出时自动删除。同机客户端按该文件连接 `dl.engine.v1.InferenceService` 即可，无需约定端口。

运行前把 ONNX Runtime 官方运行库放到 `dlengine.exe` 同目录（见[部署](#部署)）；构建阶段不下载也不链接 ONNX Runtime。

常用选项：

| 选项 | 说明 |
|---|---|
| `--listen HOST:PORT` | 监听地址，仅接受 loopback 明文本机连接（默认 `127.0.0.1:0`） |
| `--port PORT` | 仅指定端口 |
| `--endpoint PATH` | 端点描述符路径（覆盖 `VLENY_ENDPOINT_PATH` 与平台默认路径） |
| `--device auto\|cpu\|cuda[:N]` | 执行设备，默认 `auto`（见[设备选择](#设备选择)） |
| `--version`, `--help` | 版本与用法 |

环境变量 `VLENY_ENDPOINT_PATH` 指定描述符路径（必须为绝对路径），`VLENY_ENGINE_STATE_DIR` 指定模型登记持久化目录。

## 设备选择

| 取值 | 行为 |
|---|---|
| `auto`（默认） | 优先尝试 CUDA 设备 0；CUDA 不可用时回退 CPU |
| `cpu` | 只使用 CPU，不加载 CUDA 执行提供程序 |
| `cuda` / `cuda:N` | 使用指定 CUDA 设备；初始化失败时回退 CPU 并打印原因 |

- 回退时会用纯 CPU 执行提供程序重建会话：ONNX Runtime 在 `CUDA_PATH` 已设置但 cuDNN/CUDA 初始化失败时不会自动回退（[onnxruntime#21424](https://github.com/microsoft/onnxruntime/issues/21424)）。
- 会话创建后核对 EP 图分配：若 CUDA 提供程序未接管任何节点，同样按 CUDA 不可用处理并回退。
- 启动时自动把 `CUDA_PATH` 下的 `bin\x64`（CUDA 13）与 `bin`（CUDA 12），以及 `CUDNN_HOME` 下的 `bin` 前置到 `PATH`，ONNX Runtime 无需手动配置系统 PATH 即可找到 `cudart64_*`、`cublas64_*`、`cudnn64_9`。
- `GetSystemInfo` 的 `device` 与 `vram_total_bytes` 返回实际生效设备（显卡型号 `(CUDA:N)` 或 `CPU`），模型就绪后刷新。

## 部署

Windows 发布目录只保留以下文件（可直接从 ONNX Runtime 官方 `onnxruntime-win-x64-gpu_*` 压缩包的 `lib/` 目录取用）：

1. `dlengine.exe`
2. `onnxruntime.dll`
3. `onnxruntime_providers_shared.dll`
4. `onnxruntime_providers_cuda.dll`

宿主机按以下要点准备 GPU 运行环境：

1. 安装 NVIDIA 驱动（`nvidia-smi` 可见显卡）。
2. 安装 CUDA Toolkit 与 cuDNN 9，并保持与 ONNX Runtime GPU 包同大版本：ORT 1.27+ 官方 GPU 包默认 CUDA 13.0 + cuDNN 9（`onnxruntime-win-x64-gpu_cuda13-*`）；CUDA 12 环境使用 `onnxruntime-win-x64-gpu_cuda12-*`（要求 CUDA 12.8+）。
3. 设置 `CUDA_PATH`（CUDA 安装器自动设置）与 `CUDNN_HOME`（指向 cuDNN 根目录，例如 `C:\Program Files\NVIDIA\CUDNN\v9.x`）；未设置时依赖系统 `PATH`。
4. `onnxruntime.dll` 与 `onnxruntime_providers_cuda.dll` 必须来自同一个官方包；`ort` 2.0.0-rc.15 要求 ONNX Runtime 1.24+，建议直接使用 1.27 及以上（默认 CUDA 13 + cuDNN 9）。
5. 可用 `ORT_DYLIB_PATH` 显式指定 `onnxruntime.dll` 的完整路径；默认查找 exe 同目录，其次当前目录。
6. 无 NVIDIA GPU 的机器无需安装 CUDA/cuDNN，直接运行即可由 `auto` 回退 CPU。

## 开发环境

- Rust 工具链（edition 2021）
- protobuf 编译由 `protoc-bin-vendored` 提供，无需系统预装
- `ort` 使用 `load-dynamic`，编译期不下载、不链接 ONNX Runtime，因此本机没有 GPU 也能完整构建
- 本地运行（含 CPU 路径）需要把任一版本官方 ONNX Runtime 运行库（CPU 版只需 `onnxruntime.dll`，GPU 版用上面 4 个文件）放到 `target/debug` 或 `target/release` 与 exe 同目录，或设置 `ORT_DYLIB_PATH`

## 工作方式

调用方通过 `LoadModel` 声明一个 `.vlenym` 模型包并指定 `model_id`，也可以用 `InspectModel` 在不登记的情况下预检包声明的家族、任务与 Profile。引擎在登记阶段完成包完整性、manifest、Profile 与 ONNX 图的一致性校验，随后在后台自动加载并预热；模型登记随进程持久化，重启后自动恢复，显存不足时按 LRU 淘汰并按需重载。确定性失败会将模型置于终态错误，直到调用方显式 `UnloadModel`。

推理请求以 `Infer`、`InferStream`（双向流持续推帧）或 `Submit` + `Collect`（异步集合，按 `expected_count` 等齐取回）提交。每次请求包含 1–64 张图像，可以是原始像素（内联或同机共享内存）、编码图像（JPEG、PNG、WebP、BMP、TIFF、JPEG 2000）的任意组合，每张图像携带各自的尺寸与颜色格式；引擎负责弥补格式差异、按模型能力合批或逐项执行，并返回与输入同序的结果。业务错误以 `dl.engine.v1.EngineError` 详情返回，调用方按错误码决定重试。

当前支持的 Profile 为 `yolov8` 与 `yolov11` 的 `classification`、`detection`、`segmentation`、`obb`、`pose` 五类任务。

## 规范与一致性

引擎行为遵循 `inference-protocol` v1、`model-package` v1.0 及各 Profile 文档。仓库内 `proto/` 同步自规范仓库的 `proto/` 目录。实现已按 Vleny 一致性用例覆盖 manifest、包容器、解码、编码图像、预处理、RLE、几何与端点描述符各项规则。

## 许可

AGPL-3.0-only
