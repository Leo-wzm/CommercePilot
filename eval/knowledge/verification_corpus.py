"""Read-only export of the published verification snapshot. Contains no customer data."""

import argparse
import asyncio
import os
from pathlib import Path

from app.config.settings import get_settings
from app.services.container import build_container
from eval.answers.evidence_answers import write


async def export(path: Path) -> None:
    settings = get_settings()
    if (
        os.getenv("ISOLATED_BENCHMARK") != "1"
        or os.getenv("HF_HUB_OFFLINE") != "1"
        or settings.llm_configured
        or settings.embedding_configured
        or settings.knowledge_auto_bootstrap
        or "@pg:5432/cs" not in str(settings.database_url)
        or settings.qdrant_url != "http://qdrant:6333"
    ):
        raise RuntimeError("Use compose.verify.yaml only")
    app = await build_container(settings)
    try:
        assert app.snapshots
        snap = await app.snapshots.current()
        data = [c.model_dump(mode="json") for c in snap.chunks]
        assert data and len(data) == len({d["chunk_id"] for d in data})
        assert {d["knowledge_version"] for d in data} == {snap.version_id}
        write(path, data)
        print(snap.version_id, len({d["document_id"] for d in data}), len(data))
    finally:
        await app.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(export(parser.parse_args().output))
