from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.core.exceptions import RetrievalError
from app.repositories.models import ProductRow
from app.schemas.chat import ChatRequest
from app.services.catalogue import price


async def ask(backend, text, sid="catalog"):
    return await backend.chat_service.chat(
        ChatRequest(user_id="u_demo", session_id=sid, message=text), trace_id=uuid4().hex
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("帮我找耳机", "SKU-HEADSET"),
        ("想买个耳机，预算300元以内，有什么推荐？", "SKU-HEADSET"),
        ("推荐一款三百元内的降噪耳机", "SKU-HEADSET"),
        ("推荐一款不到299元的降噪耳机", ""),
        ("推荐一款零元的衣服", ""),
        ("不用再推荐手机了", ""),
        ("推荐一个给小朋友的礼物，不要杯子", ""),
        ("我想买一件有货的T恤", ""),
        ("预算不超过39块，推荐一个杯子", "SKU-MUG-CUSTOM"),
        ("给我推荐黑色耳机", ""),
        ("帮我找耳机，不要有线的", ""),
        ("给我推荐个杯子，不要定制的", ""),
        ("不用推荐耳机了", ""),
        ("请帮我推荐一款不高于38.99元的杯子", ""),
    ],
)
async def test_catalog_is_a_read_not_a_policy_claim(backend, monkeypatch, query, expected):
    loader = AsyncMock(side_effect=RetrievalError("kb unavailable"))
    monkeypatch.setattr(backend.snapshots, "current", loader)
    result = await ask(backend, query)
    assert not result.pending_action and not result.receipt
    if expected:
        assert expected in result.answer
    else:
        assert "SKU-" not in result.answer
    assert not loader.called


async def test_choice_is_bounded_and_price_rechecked(backend):
    reply = await ask(backend, "我想买个300块以内的商品，有什么推荐？")
    assert "SKU-HEADSET" in reply.answer and "SKU-MUG-CUSTOM" in reply.answer
    async with backend.session_factory() as db:
        item = await db.get(ProductRow, "SKU-HEADSET")
        item.price_cents = 30520
        item.inventory = 0
        await db.commit()
    answer = (await ask(backend, "第二款多少钱？")).answer
    assert "SKU-HEADSET" in answer and "305.20" in answer and "暂无库存" in answer
    assert "SKU-MUG-CUSTOM" in (await ask(backend, "第一个价格呢？")).answer
    answer = (await ask(backend, "第八个多少钱？")).answer
    assert "SKU-" not in answer


@pytest.mark.parametrize("q", ["清除历史记录", "换到另一单", "查询订单 ORD10003", "转人工"])
async def test_no_ordinals_across_reset(backend, q):
    await ask(backend, "我想买个300块以内的商品，有什么推荐？")
    await ask(backend, q)
    assert "SKU-" not in (await ask(backend, "第二个价格多少？")).answer


def test_price_never_converts_units():
    assert price(2399, []) == "23.99 元" and price(2399, ["currency=USD"]) == "23.99 美元"
    assert price(2399, ["currency=USD", "currency=CNY"]) is None
    assert price(2399, ["currency=EUR"]) is None
