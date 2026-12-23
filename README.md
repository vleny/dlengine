# dlengine

dlengine 是 Vleny 深度学习推理规范（[vleny/dl-specifications](https://github.com/vleny/dl-specifications)）的引擎实现。它以独立进程运行，通过 gRPC 向同机调用方提供模型生命周期管理与结构化推理服务：调用方只声明模型意图并提交图像，加载、预热、预处理、推理、解码与坐标还原全部由引擎完成。

## 快速开始

```bash
cargo build --release
./target/release/dlengine --listen 127.0.0.1:0 --endpoint /absolute/path/engine-endpoint.json
```

进程就绪后发布 `engine-endpoint.json`，声明协议包 `dl.engine.v1`、传输方式与地址；退出时自动删除。同机客户端按该文件连接 `dl.engine.v1.InferenceService` 即可，无需约定端口。

常用选项：

| 选项 | 说明 |
|---|---|
| `--listen HOST:PORT` | 监听地址，仅接受 loopback 明文本机连接（默认 `127.0.0.1:0`） |
| `--port PORT` | 仅指定端口 |
| `--endpoint PATH` | 端点描述符路径（覆盖 `VLENY_ENDPOINT_PATH` 与平台默认路径） |
| `--version`, `--help` | 版本与用法 |

环境变量 `VLENY_ENDPOINT_PATH` 指定描述符路径（必须为绝对路径），`VLENY_ENGINE_STATE_DIR` 指定模型登记持久化目录。

## 工作方式

调用方通过 `LoadModel` 声明一个 `.vlenym` 模型包并指定 `model_id`，也可以用 `InspectModel` 在不登记的情况下预检包声明的家族、任务与 Profile。引擎在登记阶段完成包完整性、manifest、Profile 与 ONNX 图的一致性校验，随后在后台自动加载并预热；模型登记随进程持久化，重启后自动恢复，显存不足时按 LRU 淘汰并按需重载。确定性失败会将模型置于终态错误，直到调用方显式 `UnloadModel`。

推理请求以 `Infer`、`InferStream`（双向流持续推帧）或 `Submit` + `Collect`（异步集合，按 `expected_count` 等齐取回）提交。每次请求包含 1–64 张图像，可以是原始像素（内联或同机共享内存）、编码图像（JPEG、PNG、WebP、BMP、TIFF、JPEG 2000）的任意组合，每张图像携带各自的尺寸与颜色格式；引擎负责弥补格式差异、按模型能力合批或逐项执行，并返回与输入同序的结果。业务错误以 `dl.engine.v1.EngineError` 详情返回，调用方按错误码决定重试。

当前支持的 Profile 为 `yolov8` 与 `yolov11` 的 `classification`、`detection`、`segmentation`、`obb`、`pose` 五类任务。

## 构建依赖

- Rust 工具链（edition 2021）
- protobuf 编译由 `protoc-bin-vendored` 提供，无需系统预装
- ONNX Runtime 由 `ort` 的 `download-binaries` 特性在构建时获取
- `ultralytics-inference` 以本地副本位于 `vendor/ultralytics-inference`（0.0.71，新增原始张量前向接口）

## 规范与一致性

引擎行为遵循 `inference-protocol` v1、`model-package` v1.0 及各 Profile 文档。仓库内 `proto/` 同步自规范仓库的 `proto/` 目录。实现已按 Vleny 一致性用例覆盖 manifest、包容器、解码、编码图像、预处理、RLE、几何与端点描述符各项规则。

## 许可

AGPL-3.0-only
