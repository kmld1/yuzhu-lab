"""Exercise the real RAG and read-only Harness with fixed model outputs."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from yuzhu_lab.harness.agent.audit import AgentAuditLog
from yuzhu_lab.harness.agent.checkpoint import CheckpointStore
from yuzhu_lab.harness.agent.loop import AgentLoop, AgentLoopConfig
from yuzhu_lab.harness.agent.model_client import ModelResponse, ModelToolCall
from yuzhu_lab.harness.agent.permissions import PermissionPolicy
from yuzhu_lab.harness.agent.registry import ToolRegistry
from yuzhu_lab.harness.agent.tools import build_default_registry, default_tool_context
from yuzhu_lab.rag.search import RagIndex
from yuzhu_lab.rag.store import build_index


class FixtureEmbedder:
    """Fixed vectors for exercising retrieval plumbing."""

    dimension = 8

    def encode_query(self, query: str) -> np.ndarray:
        digest = hashlib.sha256(query.encode("utf-8")).digest()
        vector = np.frombuffer(digest[: self.dimension], dtype=np.uint8).astype(
            "float32"
        )
        return vector / np.linalg.norm(vector)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.encode_query(text) for text in texts])


class ReadOnlyModel:
    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelResponse:
        if not messages or isinstance(messages[-1]["content"], str):
            return ModelResponse(
                "",
                [ModelToolCall("read_file", {"path": "demo.py"})],
                "demo-read",
                "tool_use",
            )
        content = messages[-1]["content"][0]
        if (
            content["type"] != "tool_result"
            or "return left + right" not in content["content"]
        ):
            raise RuntimeError(
                "the fixture source was not returned by the real read tool"
            )
        return ModelResponse(
            "add returns the sum of its arguments.", [], "demo-end", "end_turn"
        )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="yuzhu-offline-") as temporary:
        root = Path(temporary)
        source = root / "source"
        source.mkdir()
        shutil.copyfile(Path(__file__).with_name("demo.py"), source / "demo.py")
        store = root / "index"
        embedder = FixtureEmbedder()
        build_index(source, store, embedder)
        hits = RagIndex(store, embedder=embedder).load().search("add sum", final_k=1)
        if not hits or hits[0].source != "demo.py":
            raise RuntimeError("fixture citation was not returned")

        policy = PermissionPolicy.create(source)
        context = default_tool_context(policy)
        available = build_default_registry(policy, context=context)
        registry = ToolRegistry(policy, context=context)
        for definition in available.definitions():
            if definition.name == "read_file":
                registry.register(definition)
        config = AgentLoopConfig(
            project_id="public-example",
            session_id="public-demo",
            workspace=source,
            checkpoint_db=root / "state.db",
            audit_log=root / "audit.jsonl",
            retain_memory=False,
        )
        checkpoints = CheckpointStore(config.checkpoint_db)
        try:
            result = AgentLoop(
                config=config,
                model=ReadOnlyModel(),
                registry=registry,
                checkpoints=checkpoints,
                audit=AgentAuditLog(config.audit_log),
            ).run("Read demo.py and explain add.")
        finally:
            checkpoints.close()
        if result.status != "COMPLETED" or result.tool_calls != 1:
            raise RuntimeError(f"Harness demo failed: {result.status}")
        print(
            json.dumps(
                {
                    "mode": "scripted-model",
                    "citation": hits[0].citation,
                    "status": result.status,
                    "tool_calls": result.tool_calls,
                    "answer": result.final_text,
                }
            )
        )


if __name__ == "__main__":
    main()
