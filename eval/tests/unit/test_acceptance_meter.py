"""No credentials or network: pin, account, separate observations and safely resume."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from app.providers.deepseek import DeepSeekProvider
from eval.acceptance import meter
from eval.acceptance.__main__ import configuration, exclusive_run, safe_name, save
from eval.acceptance.meter import GuardedTransport, accounting, case, receipts
from eval.models.provider_study import HOST

PROMPT = [{"role": "user", "content": "A fictional request"}]


def answer(request):
    assert str(request.url) == meter.ENDPOINT
    return httpx.Response(
        200,
        json={
            "model": meter.MODEL,
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "A",
                        "reasoning_content": "not for logs",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 14,
                "completion_tokens": 1,
                "prompt_cache_hit_tokens": 8,
                "prompt_cache_miss_tokens": 6,
                "total_tokens": 15,
            },
        },
    )


def client(transport):
    return httpx.AsyncClient(base_url=HOST, transport=transport, trust_env=False)


def configured(conn):
    cfg = configuration(SecretStr("fixture-credential-only"), None)
    assert (
        cfg.database_url == "sqlite+aiosqlite:///:memory:"
        and not cfg.redis_url
        and not cfg.qdrant_url
    )
    assert not cfg.mcp_remote_url and not cfg.embedding_configured
    return DeepSeekProvider(cfg, conn)


async def test_resume_is_case_and_occurrence_specific(tmp_path):
    path = tmp_path / "ledger.sqlite"
    first = GuardedTransport(path, wire=httpx.MockTransport(answer))
    async with client(first) as conn:
        first.pin("test", "fixed")
        provider = configured(conn)
        for label in ("one", "two"):
            with case("test", label):
                result = await provider.generate(PROMPT, max_tokens=4)
                assert result.content == "A" and result.usage.total_tokens == 15
                assert result.reasoning_content is None
                assert not receipts()[0]["replayed"]
        assert accounting(first.events("test"))["ok"] == 2
    for private in (b"not for logs", b"fixture-credential-only", b"A fictional request"):
        assert private not in path.read_bytes()
    second = GuardedTransport(path, wire=httpx.MockTransport(answer))
    async with client(second) as conn:
        second.pin("test", "fixed")
        with pytest.raises(ValueError, match="changed"):
            second.pin("test", "modified")
        with case("test", "one"):
            provider = configured(conn)
            await provider.generate(PROMPT, max_tokens=4)
            await provider.generate(PROMPT, max_tokens=4)
            await provider.generate(PROMPT, max_tokens=5)
            assert [x["replayed"] for x in receipts()] == [True, False, False]
        data = accounting(second.events("test"))
        assert (data["ok"], data["attempts"], data["cache_hit_tokens"]) == (4, 4, 32)
        assert data["upper_nano_usd"] == 4 * (300 * 14 + 1200)


@pytest.mark.parametrize("what", ["address", "contact", "ceiling"])
async def test_stop_before_any_wire_traffic(tmp_path, monkeypatch, what):
    def fail(request):
        pytest.fail("unexpected wire access")

    transport = GuardedTransport(tmp_path / "local.sqlite", wire=httpx.MockTransport(fail))
    async with client(transport) as conn:
        with case("s", "t"), pytest.raises(RuntimeError):
            if what == "address":
                await conn.post("https://invalid.example/chat/completions", json={})
            else:
                monkeypatch.setattr(meter, "MAX_ATTEMPTS", 0 if what == "ceiling" else 2)
                content = "contact@example.invalid" if what == "contact" else "safe"
                await configured(conn).generate([{"role": "user", "content": content}])
        assert transport.stopped and not transport.events("s")


async def test_unusable_account_stops_further_calls(tmp_path):
    def deny(request):
        return httpx.Response(402, json={"error": "not disclosed"})

    t = GuardedTransport(tmp_path / "ledger.sqlite", wire=httpx.MockTransport(deny))
    async with client(t) as conn:
        for _ in range(2):
            with case("s", "demo"), pytest.raises(RuntimeError, match="402"):
                await configured(conn).generate(PROMPT)
        assert [e["status"] for e in t.events("s")] == [402]


def test_report_destination_and_no_clobber(tmp_path: Path):
    for unsafe in ("../test", r"x\y", "bad/name", "..", " D"):
        with pytest.raises(ValueError):
            safe_name(unsafe)
    out = tmp_path / "check.json"
    with pytest.raises(ValueError, match="private"):
        save(out, {"message": "contact@example.invalid"})
    save(out, {"n": 1})
    with pytest.raises(FileExistsError):
        save(out, {"n": 2})
    assert json.loads(out.read_bytes()) == {"n": 1}


async def test_retry_does_not_consume_a_successful_sample_position(tmp_path):
    path = tmp_path / "ledger.sqlite"
    live = []

    def transient(request):
        live.append(True)
        if len(live) == 1:
            return httpx.Response(503)
        return answer(request)

    for phase in range(2):
        t = GuardedTransport(path, wire=httpx.MockTransport(transient))
        async with client(t) as conn:
            with case("s", "one"):
                result = await configured(conn).generate(PROMPT, max_tokens=5)
                assert result.content == "A"
                assert [row["status"] for row in receipts()] == ([503, 200] if not phase else [200])
                assert receipts()[-1]["replayed"] == bool(phase)
            assert accounting(t.events("s"))["ok"] == 1
            assert len(live) == 2


async def test_resume_charges_unresolved_reservation_without_crediting_it(tmp_path):
    t = GuardedTransport(tmp_path / "ledger.sqlite", wire=httpx.MockTransport(answer))
    async with client(t) as conn:
        t.db.execute(
            "INSERT INTO calls(stage,key,bill,info) VALUES (?,?,?,?)",
            (
                "s",
                "inflight",
                meter.LIMIT,
                json.dumps({"status": -1, "upper_nano_usd": meter.LIMIT}),
            ),
        )
        assert t.recover_interrupted() == 1
        assert t.recover_interrupted() == 0
        events = t.events("s")
        assert events[0]["interrupted"] and events[0]["status"] == 0
        report = accounting(events)
        assert not (report["ok"] or report["pending"]) and report["upper_nano_usd"] == meter.LIMIT
        with case("s", "one"), pytest.raises(RuntimeError, match="ceiling"):
            await configured(conn).generate(PROMPT)
        assert len(t.events("s")) == 1


def test_process_lock_releases_without_deleting_the_file(tmp_path):
    with exclusive_run(tmp_path):
        with pytest.raises(RuntimeError, match="already active"), exclusive_run(tmp_path):
            pytest.fail("concurrent run accepted")
    with exclusive_run(tmp_path):
        assert (tmp_path / "active.lock").exists()


@pytest.mark.parametrize("bad", ["unexpected-model", "malformed"])
async def test_invalid_success_is_not_a_verified_completion(tmp_path, bad):
    def wire(request):
        doc = answer(request).json()
        if bad == "malformed":
            doc.pop("usage")
        else:
            doc["model"] = bad
        return httpx.Response(200, json=doc)

    t = GuardedTransport(tmp_path / "ledger.sqlite", wire=httpx.MockTransport(wire))
    async with client(t) as conn:
        with case("s", "one"), pytest.raises((RuntimeError, KeyError)):
            await configured(conn).generate(PROMPT)
        event = t.events("s")[0]
        assert event["http_status"] == 200 and event["status"] == 0
        assert not accounting([event])["ok"]
        assert t.db.execute("SELECT answer FROM calls").fetchone()[0] is None


def test_dialogue_initial_version_is_fixture_scoped_and_tracks_publication(tmp_path):
    from app.retrieval import snapshots
    from eval.acceptance.dialogue import initial_publication

    original = snapshots.new_id
    f = tmp_path / "policy.md"
    f.write_text("One", encoding="utf8")
    with initial_publication(tmp_path) as first:
        assert first.startswith("kb_") and len(first) == 35
        assert snapshots.new_id("kb_") == first
        assert snapshots.new_id("other_") != snapshots.new_id("other_")
    assert snapshots.new_id is original
    with initial_publication(tmp_path) as second:
        assert first == second
    f.write_text("Two", encoding="utf8")
    with pytest.raises(RuntimeError, match="test error"), initial_publication(tmp_path) as revised:
        assert first != revised
        raise RuntimeError("test error")
    assert snapshots.new_id is original and original("kb_") != original("kb_")
