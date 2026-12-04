# 宇铸 YUZHU LAB

简体中文 · [English](README_EN.md)

本地小模型运行时与 Coding Agent 研究工具链。可以单独验证混合检索、工具协议、权限检查与任务恢复，再接入自备模型评估端到端表现。

**v1.0.0 为 Source-Only 正式发行。** [下载源码与校验文件](https://github.com/kmld1/yuzhu-lab/releases/tag/v1.0.0)。源码使用 Python、PyTorch、Transformers、PEFT、FastAPI、FAISS 和 BM25S。

## 无模型快速开始

这些命令用于包含 CPU 锁与示例的维护源码检出。冻结的 v1.0.0 ZIP 保留原样，使用其中的 [Quickstart](https://github.com/kmld1/yuzhu-lab/blob/v1.0.0/docs/QUICKSTART.md)。在 Python 3.14 独立虚拟环境中运行以下命令。示例仅索引公开的 `examples/demo.py`，运行时使用临时目录、确定性假向量和脚本化模型。

```sh
python -m pip install --require-hashes -r requirements-cpu.lock.txt
python -m examples.offline_demo
python -m unittest discover -s tests -t . -p "test_*.py"
python -m unittest tests.test_h5_2_mcp_server
```

实测示例返回 `demo.py:1-2 (add)`、`COMPLETED` 和 `tool_calls=1`。真实的 RAG、只读工具和 Checkpoint 参与执行，模型输出来自固定脚本。

## 模块与数据流

```mermaid
flowchart LR
  CLI[Harness CLI / MCP stdio] --> H[Agent loop and context budget]
  H --> P[Tool registry and permission policy]
  H --> C[(SQLite checkpoint and audit)]
  H --> M[Anthropic-compatible model port]
  H --> R[FAISS and BM25S retrieval]
  S[Source admission] --> R
  H --> O[Optional Hindsight]
  M --> T[Local FastAPI runtime]
  T --> W[MiniCPM5 and PEFT adapter]
```

## 安装与运行模型

完整运行栈用 `python -m pip install .`。使用 `python -m pip install build` 和 `python -m build` 从维护源码生成 Python 发行包。模型配置、CLI、独立 RAG、MCP stdio 和安装步骤见[快速开始](docs/QUICKSTART.md)与[模型配置](docs/MODEL_SETUP.md)。

本地 Runtime 需要 MiniCPM5-2B 权重、独立获取的可用 PEFT Adapter、Adapter 摘要及 CUDA。源码包含 OpenAI 与 Anthropic 风格的 HTTP 服务端。Harness 已连接的客户端使用 Anthropic Messages、健康检查及分词计数扩展，更换端点前需要验证这些接口。当前 Runtime 不支持 Base-Only。CPU 示例没有加载模型或 Adapter，也没有验证 GPU 推理。

## 安全与研究边界

- 默认关闭命令执行。工具策略与评测来源过滤运行于进程内，宿主机权限是实际隔离边界。
- P04.0 Adapter、训练及评测数据、权重与凭据均未随源代码发行。P04.2 未启动。
- 旧 RAG 曾包含评测资产。修复前成绩存在污染，独立留出集尚缺，历史结果见[已知限制](docs/KNOWN_LIMITATIONS.md)。

项目处于维护阶段。参阅[路线图](ROADMAP.md)、[贡献指南](CONTRIBUTING.md)与[安全报告渠道](SECURITY.md)。

项目源码采用 [Apache-2.0](LICENSE)，见 [NOTICE](NOTICE) 与[第三方声明](THIRD_PARTY_NOTICES.md)。
