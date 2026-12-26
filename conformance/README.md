# conformance

本目录保存 `vleny-conformance` 运行器覆盖的一致性用例只读快照。

## 上游来源

- 权威位置：`vleny/dl-specifications` 仓库的 `conformance/` 目录（[GitHub](https://github.com/vleny/dl-specifications)）。
- 用例协议、`input` 契约、错误码与字段路径以上游 `conformance/README.md` 为准；用例结构以上游 `conformance/schema/case.schema.json` 为准，版本映射见上游 `conformance/spec-versions.json`。
- 用例由规范正文、示例与边界手工推导，**禁止用被测实现生成或修改 `expect`**。本仓不得就地编辑用例；发现用例与规范冲突时先修正上游，再按下方步骤重新同步。
- 按上游拷贝契约不记录提交哈希；各类别的来源 tag 见下表：

| 目录 | 来源 tag |
|---|---|
| `cases/manifest/`、`cases/vlenym/`、`cases/geometry/`、`cases/rle/`、`cases/preprocess/`、`cases/decode/`、`cases/imaging/` | `inference-v1-rc.5` |
| `cases/endpoint/`、`cases/protocol/` | `inference-v1-rc.6` |

## 覆盖范围

快照只包含本运行器覆盖的类别：

| 目录 | 用例数 | 对应规范 |
|---|---|---|
| `cases/manifest/` | 24 | `specs/model-package.md` §4–§9 |
| `cases/vlenym/` | 24 | `specs/model-package.md` §2–§9、`specs/inference-protocol.md` §2.1、§2.8 |
| `cases/geometry/` | 18 | `specs/annotation-export.md` §4.4、`profiles/yolov8/common.md` §4 |
| `cases/rle/` | 14 | `specs/inference-protocol.md` §4.2 |
| `cases/preprocess/` | 16 | `profiles/yolov8/common.md` §2.1、§2.2 |
| `cases/decode/` | 26 | `profiles/README.md` 与各 Profile |
| `cases/endpoint/` | 39 | `specs/inference-protocol.md` §1.2 |
| `cases/imaging/` | 17 | `specs/inference-protocol.md` §3.2、`specs/annotation-export.md`（由 `tests/imaging_conformance.rs` 独立运行） |
| `cases/protocol/` | 54 | `specs/inference-protocol.md` §2–§4 |

`imaging` 用例已纳入快照，由 `tests/imaging_conformance.rs` 独立运行；`vleny-conformance` 运行器覆盖其余八类（含 `protocol`），不运行 imaging。

未纳入的类别：

- `annotation`：`dataset.json` 是训练/标注交付物，引擎运行时不消费，按“足够克制”原则不纳入引擎一致性范围。上游位置：`vleny/dl-specifications` 的 `conformance/cases/annotation/`。

运行器默认（不带 `--filter`）只扫描上述八个已覆盖类别；显式 `--filter` 指定 imaging 或其他类别按参数错误处理（退出码 `2`）。

## 同步方法

在有上游检出的环境中，按上表来源 tag 将各类别整目录复制到本目录（只增删文件，不修改内容；上游工作树不干净时先用 `git archive <tag>` 解到临时目录再复制）：

```bash
# manifest 取自 inference-v1-rc.5（vlenym/geometry/rle/preprocess/decode/imaging 同）
git -C ../dl-specifications archive inference-v1-rc.5 conformance/cases/manifest | tar -x -C /tmp/spec-sync
cp -r /tmp/spec-sync/conformance/cases/manifest conformance/cases/manifest
# endpoint、protocol 取自 inference-v1-rc.6
git -C ../dl-specifications archive inference-v1-rc.6 conformance/cases/endpoint conformance/cases/protocol | tar -x -C /tmp/spec-sync
cp -r /tmp/spec-sync/conformance/cases/endpoint /tmp/spec-sync/conformance/cases/protocol conformance/cases/
```

同步后更新本文件的用例数，并运行：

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
