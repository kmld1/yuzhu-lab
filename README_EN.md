# YUZHU LAB

[简体中文](README.md) · English

A local small-model runtime and research harness for coding agents. Verify retrieval, tool protocols, permission checks, and recovery with fixtures, then connect a compatible model for separate end-to-end evaluation.

**v1.0.0 is a source-only release.** [Download the source and checksums](https://github.com/kmld1/yuzhu-lab/releases/tag/v1.0.0). The stack uses Python, PyTorch, Transformers, PEFT, FastAPI, FAISS, and BM25S.

## Start without a model

These commands require a maintenance source checkout containing the CPU lock and example. The frozen v1.0.0 ZIP has its [original quickstart](https://github.com/kmld1/yuzhu-lab/blob/v1.0.0/docs/QUICKSTART.md). Use Python 3.14 in a fresh virtual environment. The example indexes the public `examples/demo.py` fixture with fixed vectors and runs a scripted read-only model in a temporary directory.

```sh
python -m pip install --require-hashes -r requirements-cpu.lock.txt
python -m examples.offline_demo
python -m unittest discover -s tests -t . -p "test_*.py"
python -m unittest tests.test_h5_2_mcp_server
```

The measured example returns the citation `demo.py:1-2 (add)`, status `COMPLETED`, and `tool_calls=1`. It exercises real RAG, the file-reading tool, and checkpointing with canned model outputs.

## Architecture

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

## Full runtime and source builds

Use `python -m pip install .` for the full stack and install the `build` frontend before running `python -m build` to build distributions from the checkout. See the [quickstart](docs/QUICKSTART.md) and [model setup](docs/MODEL_SETUP.md) for the CLI, standalone RAG, MCP, and installation.

The local runtime needs MiniCPM5-2B weights, a compatible PEFT adapter obtained separately, its digest, and CUDA. It serves OpenAI- and Anthropic-style HTTP endpoints. The Harness HTTP client uses Anthropic Messages plus health and token-count extensions. Check these interfaces before switching endpoints. The current runtime requires an adapter. The CPU demo does not validate base-only or GPU inference.

## Security and research limits

- Command execution defaults to off. Tool permissions and evaluation source filters are application checks. Actual isolation relies on operating-system permissions.
- The source bundle excludes weights, the P04.0 adapter, training and evaluation assets, and credentials. P04.2 training has not started.
- An earlier RAG index included evaluation material. Results from before the fix are contaminated. Independent held-out results remain unavailable. See the [known limitations](docs/KNOWN_LIMITATIONS.md).

The project is in maintenance. See the [roadmap](ROADMAP.md), [contribution guide](CONTRIBUTING.md), and [private reporting policy](SECURITY.md).

Project source is [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md).
