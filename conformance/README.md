# conformance

本目录保存 `vleny-conformance` 运行器覆盖的一致性用例只读快照。

## 上游来源

- 权威位置：`vleny/dl-specifications` 仓库的 `conformance/` 目录（[GitHub](https://github.com/vleny/dl-specifications)）。
- 用例协议、`input` 契约、错误码与字段路径以上游 `conformance/README.md` 为准；用例结构以上游 `conformance/schema/case.schema.json` 为准，版本映射见上游 `conformance/spec-versions.json`。
- 同步快照提交：`69960c51b2178d28dc92b8d62cf9c9c22efda71b`（2026-12-23，`specs: 补齐 opset 范围与 created_at 格式，统一 CA 证书校验字段路径`）。
- 用例由规范正文、示例与边界手工推导，**禁止用被测实现生成或修改 `expect`**。本仓不得就地编辑用例；发现用例与规范冲突时先修正上游，再按下方步骤重新同步。

## 覆盖范围

快照只包含本运行器覆盖的类别：

| 目录 | 用例数 | 对应规范 |
|---|---|---|
| `cases/manifest/` | 66 | `specs/model-package.md` §4–§9 |
| `cases/vlenym/` | 73 | `specs/model-package.md` §2–§9、`specs/inference-protocol.md` §2.1、§2.8 |
| `cases/geometry/` | 39 | `specs/annotation-export.md` §4.4、`profiles/yolov8/common.md` §4 |
| `cases/rle/` | 23 | `specs/inference-protocol.md` §4.2 |
| `cases/preprocess/` | 19 | `profiles/yolov8/common.md` §2.1、§2.2 |
| `cases/decode/` | 32 | `profiles/README.md` 与各 Profile |
| `cases/endpoint/` | 58 | `specs/inference-protocol.md` §1.2 |

未纳入的类别：

- `imaging`：由独立 PR 负责，本运行器不实现 imaging 适配，也不运行其用例。上游位置：`vleny/dl-specifications` 的 `conformance/cases/imaging/`。
- `annotation`：`dataset.json` 是训练/标注交付物，引擎运行时不消费，按“足够克制”原则不纳入引擎一致性范围。上游位置：`vleny/dl-specifications` 的 `conformance/cases/annotation/`。

运行器默认（不带 `--filter`）只扫描上述七个已覆盖类别；显式 `--filter` 指定其他类别按参数错误处理（退出码 `2`）。

## 同步方法

在有上游检出的环境中，将上游快照提交中的覆盖类别复制到本目录（只增删文件，不修改内容）：

```bash
# 上游仓库（示例路径）已检出到目标提交
git -C ../dl-specifications checkout 69960c51b2178d28dc92b8d62cf9c9c22efda71b
# 同步覆盖类别（只读复制，不编辑用例）
rm -rf conformance/cases
mkdir -p conformance/cases
for c in manifest vlenym geometry rle preprocess decode endpoint; do
  cp -r ../dl-specifications/conformance/cases/"$c" conformance/cases/"$c"
done
```

同步后更新本文件的快照提交与用例数，并运行：

```bash
cargo run --bin vleny-conformance -- --cases conformance/cases --json
cargo test --locked
```

## 运行

```bash
cargo run --bin vleny-conformance -- --cases conformance/cases
cargo run --bin vleny-conformance -- --cases conformance/cases --filter rle --json
```

CLI 协议、JSON 报告格式与退出码见上游 `conformance/README.md` §3；`tests/conformance.rs` 在 `cargo test --locked` 中自动运行全部 vendored 用例。
