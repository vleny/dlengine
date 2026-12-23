# dlengine

Rust 实现的 [vleny/dl-specifications](../specifications) 推理引擎，按 `specs/inference-protocol.md`（v1）通过 gRPC 提供服务，使用 `ultralytics-inference`（ONNX Runtime）执行模型。

## 构建与运行

```bash
cargo build --release
./target/release/dlengine --listen 127.0.0.1:0 --endpoint /path/to/engine-endpoint.json
```

参数：

- `--listen HOST:PORT`：监听地址，仅允许 loopback（`127.0.0.1` / `::1`）明文 TCP；默认 `127.0.0.1:0`（随机端口）。
- `--port PORT`：单独指定端口。
- `--endpoint PATH`：端点描述符路径，优先级同 `VLENY_ENDPOINT_PATH` > 平台默认路径。
- `--version` / `--help`。

环境变量：

- `VLENY_ENDPOINT_PATH`：覆盖端点描述符路径（必须为绝对路径）。
- `VLENY_ENGINE_STATE_DIR`：模型登记持久化目录，默认位于系统本地数据目录。

监听就绪后以临时文件 + rename 原子发布 `engine-endpoint.json`（`endpoint_version: 1`、`proto_package: "dl.engine.v1"`、`transport: "tcp"`、`address`、`tls`），退出时删除。

## 实现范围

- **RPC**：`LoadModel`、`InspectModel`、`UnloadModel`、`Infer`、`InferStream`、`Submit`、`Collect`、`GetSystemInfo`、`RegisterShmPool`；gRPC 消息上限固定 135266304 字节；业务错误以 `google.rpc.Status.details` 中 `dl.engine.v1.EngineError` 返回。
- **模型包**：`.vlenym` ZIP 校验（`model.onnx` 必须 ZSTD、条目白名单、路径安全）、`manifest.json` 外壳与 Profile 校验、解压后 `model.onnx` 的 SHA256 校验、ONNX 图结构（opset、输入输出名、形状、dtype、batch 维）交叉校验、可合批判定。
- **Profile**：`yolov8` / `yolov11` × `classification` / `detection` / `segmentation` / `obb` / `pose`；预处理（letterbox / Resize+CenterCrop、OpenCV/PIL 双线性、颜色兜底与日志）、解码（NMS、OBB 多边形 IoU、分割掩码 RLE、姿态关键点）、参数覆盖与校验。
- **编码图像**：JPEG、PNG、WebP、BMP、TIFF、JPEG 2000 探测与解码边界校验。
- **输入载荷**：内联 `pixels`、`shm`（Windows `OpenFileMappingW` / Unix `shm_open`，会话与槽位 `seq`/占用原子校验）、`encoded`；多输入项执行与原生合批。
- **生命周期**：登记持久化与重启恢复、自动就绪/预热、LRU 淘汰、终态 `MODEL_STATE_ERROR` 持久化、LIFO 无关的模型幂等与冲突判定。
- **辅助模块**：`endpoint`（描述符与路径/权限校验，供运行时复用）、`validate`（标注几何校验）。

## 目录

- `src/main.rs`：进程入口、端点发布与 gRPC 服务装配
- `src/service.rs`：gRPC 服务实现（流式上传、InferStream 并发帧、Submit/Collect 集合）
- `src/engine.rs`：模型登记、生命周期、请求校验与推理管线
- `src/manifest.rs`、`src/vlenym.rs`、`src/onnx_check.rs`：模型包契约与校验
- `src/decode.rs`、`src/geom.rs`、`src/imaging.rs`：解码、几何/预处理、编码图像
- `src/shm.rs`、`src/err.rs`、`src/proto.rs`：共享内存、错误模型、protobuf 生成
- `src/endpoint.rs`、`src/validate.rs`：端点描述符与标注几何辅助校验
- `proto/`：协议与 ONNX protobuf 定义
- `vendor/ultralytics-inference/`：`ultralytics-inference` 0.0.71 本地副本，新增原始前向接口 `run_raw`

## 一致性

按 `G:/vkit/conformance` 用例验证：`manifest`、`vlenym`、`decode`、`imaging`、`preprocess`、`rle`、`geometry` 全部通过；`endpoint` 用例使用旧 proto 包名 `vision.engine.v1`（规范已改为 `dl.engine.v1`），除该包名差异外全部通过。
