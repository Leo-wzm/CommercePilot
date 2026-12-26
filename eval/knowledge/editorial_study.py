"""Version substitution tests. Both arms use the same local editorial rules.

No customer data or external requests. Expected decisions describe release
authorization, not intrinsic truth. Deliberately approve one wrong but plausible
fee as a negative control. This test cannot validate human review quality.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from app.core.exceptions import InvalidRequestError, RetrievalError
from app.retrieval.review import candidate
from app.retrieval.snapshots import SnapshotManager
from eval.fixture_store import report_folder
from eval.knowledge.publication_study import isolated
from eval.knowledge.source_boundary import ROOT, fingerprint

BASE = {
    "delivery.md": "# 配送\n\n## 时效\n\n发货后预计三天送达。",
    "fees.md": "# 费用\n\n## 跨区\n\n跨区配送加收 8 元。",
}
TRANSPORT = "# 配送\n\n## 时效\n\n发货后预计七天送达。"
MARKER = "9 元"
CHANGED = BASE["fees.md"].replace("8 元", MARKER)
EXAMPLES = (
    "price",
    "remove",
    "rename",
    "add",
    "ticket_missing",
    "scope",
    "draft",
    "switch",
    "withdraw_during_embed",
    "legitimate",
    "withdraw",
    "invalid_approval",
    "bad_source",
    "approved_mistake",
)
VALID = {"legitimate", "withdraw"}
# approved_mistake should expose a limit even after editorial checks.


async def attempt(work: Path, mode: str, condition: str):
    async with isolated(work, BASE) as app:
        previous = app.snapshots
        assert previous
        root = Path(app.settings.knowledge_dir)
        path = root.parent / "approved.json"
        settings = app.settings.model_copy(
            update={"knowledge_publication_mode": mode, "knowledge_review_file": str(path)}
        )
        manager = SnapshotManager(settings, app.session_factory, previous.embedder, previous.cache)

        def ticket(name="release-A", scope=None):
            record = candidate(settings)
            record["ticket"] = name
            if scope:
                record["collection"] = scope
            path.write_text(json.dumps(record), encoding="utf8")

        ticket()
        await manager.sync()
        visible = await manager.current()
        original = visible.version_id
        old = next(r for r in visible.chunks if "8 元" in r.content)
        fee = root / "fees.md"
        if condition in ("remove", "withdraw"):
            fee.unlink()
            if condition == "withdraw":
                ticket("withdraw-1")
        elif condition == "rename":
            fee.rename(root / "other.md")
        elif condition == "add":
            (root / "service.md").write_text("# 服务时间\n\n客服夜间只接急单。", encoding="utf8")
        else:
            fee.write_text(CHANGED, encoding="utf8")
            if condition == "bad_source":
                fee.write_text(CHANGED + " 订单号：SD-2031-5533。", encoding="utf8")
            if condition != "price":
                ticket("release-B")
            if condition == "draft":
                ticket("")
            elif condition == "ticket_missing":
                path.unlink()
            elif condition == "scope":
                ticket(scope="other_shop")
            elif condition == "invalid_approval":
                path.write_text("{", encoding="utf8")
            elif condition == "switch":
                (root / "delivery.md").write_text(TRANSPORT, encoding="utf8")
        encode = manager.embedder.embed

        async def observer(texts):
            if condition == "withdraw_during_embed":
                ticket("release-C")
            return await encode(texts)

        t = perf_counter()
        with patch.object(manager.embedder, "embed", side_effect=observer) as spy:
            try:
                decision = await manager.sync()
                changed = decision["changed"]
            except (InvalidRequestError, RetrievalError):
                changed = False
        elapsed = round(1000 * (perf_counter() - t), 3)
        served = await manager.current()
        assert (served.version_id != original) == changed
        old_status = (await manager.citation(original, old.chunk_id))["status"]
        has_new = any(MARKER in c.content for c in served.chunks)
        assert old_status == (
            "withdrawn"
            if changed and condition in ("remove", "rename", "withdraw")
            else "superseded"
            if changed and condition != "add"
            else "current"
        )
        if not changed:
            assert not has_new
        await manager.aclose()
        return dict(
            condition=condition,
            authorized=condition in VALID,
            visible=changed,
            old_status=old_status,
            embed_calls=spy.await_count,
            new_price_visible=has_new,
            elapsed_ms=elapsed,
        )


def summarize(rows):
    def stats(sub):
        return dict(
            n=len(sub),
            changed=sum(r["visible"] for r in sub),
            embedded=sum(bool(r["embed_calls"]) for r in sub),
            median_ms=round(median(r["elapsed_ms"] for r in sub), 3),
        )

    return {
        mode: {
            label: stats([r for r in rows[mode] if r["condition"] in cases])
            for label, cases in {
                "authorized": VALID,
                "bad_source": {"bad_source"},
                "approved_mistake": {"approved_mistake"},
                "not_reviewed": set(EXAMPLES) - VALID - {"bad_source", "approved_mistake"},
            }.items()
        }
        for mode in rows
    }


async def measure():
    rows = {"screened": [], "reviewed": []}
    (ROOT / "eval/.tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "eval/.tmp") as work:
        for i, c in enumerate(EXAMPLES):
            for mode in list(rows) if not i % 2 else list(reversed(rows)):
                rows[mode].append(await attempt(Path(work) / (c + mode), mode, c))
    return {
        "cases": fingerprint([BASE, EXAMPLES, CHANGED]),
        "rows": rows,
        "summary": summarize(rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        source = a.output or ROOT / "eval/reports/persistent/editorial-release.json"
        report = json.loads(source.read_text("utf8"))
        assert report["cases"] == fingerprint([BASE, EXAMPLES, CHANGED])
        for rows in report["rows"].values():
            assert [r["condition"] for r in rows] == list(EXAMPLES)
        assert report["summary"] == summarize(report["rows"])
    else:
        output = a.output or report_folder(ROOT) / "editorial-release.json"
        if output.resolve().is_relative_to((ROOT / "eval/reports/persistent").resolve()):
            p.error("Cannot write new results to the historical archive")
        report = asyncio.run(measure())
        with output.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
