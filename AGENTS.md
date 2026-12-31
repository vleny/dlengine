# AGENTS.md

- 所有提交与内容更新调整（不只 PR，提交、推送、合并、同步上游、改写代码/文档/配置等任何改动）都必须对照本机近期提交（前几次修复的问题、引入的规范与项目约定）复查，避免重新引入已修复的问题或违背既有约定；PR 合并或同步上游时还必须先同步上游最新变更并处理冲突，不能只解冲突或简单相加。
- git 提交信息、PR 标题与正文使用中文；代码标识符与既有英文技术术语保持原样。
- 发版约定：软件版本独立编号，不与协议或 Profile 版本对应；每次发版在 README 版本表登记所支持的协议与 Profile 版本，Release 说明同步标注。
- 项目自定义环境变量一律使用 `VLENY_` 前缀；约定俗成的第三方变量（如 `CUDA_HOME`、`CUDA_PATH`、`CUDNN_HOME`、`ORT_DYLIB_PATH`、`PROTOC`）使用其常规名称，并支持 `VLENY_` 同名覆盖在前、常规名称回退在后。
- 离线约束：引擎运行在无外网的内部/供应商环境，`dlengine` 进程运行时不得发起任何外部网络请求，不得自动下载依赖、模型权重、ONNX Runtime 或其他运行时库，也不得做更新检查；不得实现类似 YOLO 官方工具的自动下载逻辑。
  - 禁止引入或启用自动下载能力：包括但不限于 `ort` 的 `download-binaries`、`fetch-models` 特性与 `commit_from_url`，HTTP 客户端依赖（如 `reqwest`、`ureq`、`curl` 等），以及调用外部命令下载。
  - 模型只允许来自本地路径或 gRPC 流上传的 `.vlenym` 包；ONNX Runtime 只允许从本机已有文件加载（`VLENY_ORT_DYLIB_PATH`、`VLENY_ORT_DYLIB_SEARCH_PATH`、exe 同目录或系统搜索路径）；OpenVINO 插件 EP 只允许从本机已有文件加载（`VLENY_OPENVINO_HOME`、`OPENVINO_HOME` 或 exe 同目录）；ONNX external data 一律拒绝。
  - 缺少依赖或模型文件时必须返回明确错误，不得回退到网络下载。
  - 网络仅用于监听本机回环地址（`127.0.0.1` / `::1`）提供 gRPC 服务，不得主动连接外部地址。
  - 构建/打包脚本只允许现有的、固定版本并校验 SHA-256 的获取逻辑：ONNX Runtime 官方包，以及 OpenVINO 插件 EP 官方 NuGet 包（`Intel.ML.OnnxRuntime.EP.OpenVINO` 1.9.0）；包内 ORT DLL（含 TensorRT 变体的 `onnxruntime_providers_tensorrt.dll`）必须来自同一个官方包（`onnxruntime.dll` 运行时加载 `onnxruntime_providers_shared.dll`，并通过它把主机接口表交给 CUDA/TensorRT provider；版本不一致会导致接口不匹配）；OpenVINO 插件与 OpenVINO 运行时 DLL 必须来自同一个插件包（版本或 SxS manifest 不一致会导致插件加载失败）；不得把下载逻辑带入引擎运行时或新增隐式下载。
