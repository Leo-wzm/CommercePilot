"""Controlled recovery of real Qdrant test collections. Only anonymous synthetic shop terms."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from statistics import median
from typing import Any

if __name__ == "__main__" and "--code-root" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--code-root") + 1]).resolve()))

from pydantic import SecretStr
from qdrant_client import QdrantClient, models
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config.settings import Settings
from app.providers.fake import FakeEmbeddingProvider
from app.repositories.db import init_schema
from app.retrieval.cache import MemoryRetrievalCache
from app.retrieval.snapshots import SnapshotManager
from app.retrieval.vector import QdrantVectorStore, stable_point_id
from eval.fixture_store import scratch

SCENARIOS = (
    "normal",
    "absent",
    "one_missing",
    "orphan",
    "id_swap",
    "text",
    "version",
    "direction",
    "zero",
    "metric",
    "other_dimension",
)


class Counting(FakeEmbeddingProvider):
    def __init__(self):
        super().__init__(dim=16)
        self.calls = 0

    async def embed(self, texts):
        self.calls += len(texts)
        return await super().embed(texts)


def inject(cl: QdrantClient, collection: str, scenario: str, uid: str, dim: int) -> None:
    if scenario in {"metric", "other_dimension", "absent"}:
        cl.delete_collection(collection)
        if scenario != "absent":
            cl.create_collection(
                collection,
                vectors_config=models.VectorParams(
                    size=dim + int(scenario == "other_dimension"),
                    distance=models.Distance.DOT
                    if scenario == "metric"
                    else models.Distance.COSINE,
                ),
            )
        return
    point = cl.retrieve(collection, ids=[uid], with_vectors=True, with_payload=True)[0]
    if scenario in {"id_swap", "one_missing"}:
        cl.delete(collection, points_selector=models.PointIdsList(points=[uid]), wait=True)
    if scenario in {"id_swap", "orphan", "direction", "zero"}:
        payload = point.payload
        v = point.vector
        assert isinstance(v, list) and len(v) == dim
        if scenario == "direction":
            assert all(isinstance(x, float | int) for x in v)
            v = [-float(x) for x in v if isinstance(x, float | int)]
        elif scenario == "zero":
            v = [0.0] * dim
        row = models.PointStruct(
            id=uuid.uuid4().hex if scenario in {"id_swap", "orphan"} else uid,
            payload=payload,
            vector=v,
        )
        cl.upsert(collection, points=[row], wait=True)
    if scenario in {"text", "version"}:
        cl.set_payload(
            collection,
            payload={"content": "错误的期限"}
            if scenario == "text"
            else {"knowledge_version": "other"},
            points=[uid],
            wait=True,
        )


def healthy(cl: QdrantClient, name: str, expected: dict, version: str, dim: int) -> bool:
    if not cl.collection_exists(name) or cl.count(name, exact=True).count != len(expected):
        return False
    config = cl.get_collection(name).config.params.vectors
    if (
        not isinstance(config, models.VectorParams)
        or config.distance != models.Distance.COSINE
        or config.size != dim
    ):
        return False
    hits = cl.retrieve(name, ids=list(expected), with_payload=True, with_vectors=True)
    if len(hits) != len(expected):
        return False
    for hit in hits:
        orig = expected.get(str(hit.id))
        if not orig or not orig.payload or not orig.vector or not hit.payload or not hit.vector:
            return False
        if hit.payload != {**orig.payload, "knowledge_version": version}:
            return False
        if any(abs(v - w) > 1e-5 for v, w in zip(hit.vector, orig.vector, strict=True)):
            return False
    return True


async def probe(factory, root: Path, cl: QdrantClient, scenario: str, url: str) -> dict[str, Any]:
    cfg = Settings(
        _env_file=None,
        app_env="testing",  # type: ignore[call-arg]
        qdrant_url=url,
        qdrant_collection="restore_test_" + uuid.uuid4().hex,
        knowledge_dir=str(root),
        unstructured_enabled=False,
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        local_embedding_enabled=False,
        redis_url="",
        cross_encoder_enabled=False,
    )
    emb = Counting()
    manager = SnapshotManager(cfg, factory, emb, MemoryRetrievalCache(ttl_seconds=60))
    prefix = cfg.qdrant_collection + "_"
    candidate_names: set[str] = set()
    try:
        first = await manager.sync()
        old = prefix + first["version"]
        candidate_names.add(old)
        snap = await manager.current()
        ids = [stable_point_id(c.chunk_id) for c in snap.chunks]
        assert len(ids) == 4
        expected = {
            str(p.id): p for p in cl.retrieve(old, ids=ids, with_payload=True, with_vectors=True)
        }
        assert healthy(cl, old, expected, snap.version_id, emb.dim)
        inject(cl, old, scenario, ids[0], emb.dim)
        assert healthy(cl, old, expected, snap.version_id, emb.dim) == (scenario == "normal")
        emb.calls = 0
        started = time.perf_counter()
        result = await manager.sync()
        sync_ms = round(1000 * (time.perf_counter() - started), 2)
        chosen = await manager.head()
        assert chosen
        target = prefix + chosen
        candidate_names.add(target)
        ok = healthy(cl, target, expected, chosen, emb.dim)
        switched = bool(result["changed"]) and chosen != snap.version_id
        again = await manager.sync()
        unchanged = bool(not again["changed"] and again["version"] == chosen)
        candidate_names.add(prefix + again["version"])
        return {
            "case": scenario,
            "intact": ok,
            "switched": switched,
            "no_op_after": unchanged,
            "embedded": emb.calls,
            "sync_ms": sync_ms,
            "pass": ok and unchanged and emb.calls == 0 and switched == (scenario != "normal"),
        }
    finally:
        await manager.aclose()
        for name in candidate_names:
            if name.startswith(prefix + "kb_") and cl.collection_exists(name):
                store = QdrantVectorStore(url, name, emb.dim)
                try:
                    store.delete_collection()
                finally:
                    store.close()


async def measure(args):
    url = os.environ.get("TEST_QDRANT_URL", "")
    if url != "http://127.0.0.1:16365":
        raise ValueError("For the isolated compose.verify.yaml local test server only")
    cl = QdrantClient(url=url)
    root = scratch(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        kb = Path(tmp) / "corpus"
        kb.mkdir()
        for i in range(4):
            (kb / f"p{i}.md").write_text(
                f"# 退换货范围{i}\n\n品类{i} 签收后七天 可申请审核。", "utf8"
            )
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{(Path(tmp)/'probe.db').resolve().as_posix()}"
        )
        try:
            await init_schema(engine)
            factory = async_sessionmaker(engine, expire_on_commit=False)
            rows = []
            for _ in range(args.rounds):
                for name in SCENARIOS:
                    rows.append(await probe(factory, kb, cl, name, url))

            def group(field):
                return [r["sync_ms"] for r in rows if (r["case"] == "normal") == field]

            out = {
                "scope": "SQLite, Qdrant, synthetic 4 clauses, fake embeddings 16D. Time for sync only.",
                "rounds": args.rounds,
                "total": len(rows),
                "passed": sum(r["pass"] for r in rows),
                "unchanged_median_ms": median(group(True)),
                "fault_median_ms": median(group(False)),
                "rows": rows,
            }
            print({k: v for k, v in out.items() if k != "rows"})
            with args.output.open("x", encoding="utf8", newline="\n") as f:
                json.dump(out, f, indent=2)
                f.write("\n")
        finally:
            await engine.dispose()
            cl.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--code-root", type=Path)
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 11))
    asyncio.run(measure(parser.parse_args()))
