"""Send real HTTP requests to two API instances in the throwaway verification network."""

import asyncio
import json
import os
from uuid import uuid4

import httpx
from sqlalchemy import func, select

from app.config.settings import get_settings
from app.core.time import utcnow
from app.repositories.db import create_engine, create_session_factory
from app.repositories.models import AuditLogRow, OrderItemRow, OrderRow, PendingActionRow, RefundRow

URLS = ["http://api:8000/api/v1", "http://peer:8000/api/v1"]


async def main():
    settings = get_settings()
    if (
        os.getenv("ISOLATED_BENCHMARK") != "1"
        or settings.llm_configured
        or not settings.database_url.endswith("@pg:5432/cs")
    ):
        raise RuntimeError("Only use the isolated verification stack.")
    engine = create_engine(settings)
    factory = create_session_factory(engine)

    async def order():
        oid = "ORD" + str(uuid4().int)[:14]
        async with factory() as db:
            db.add(
                OrderRow(
                    order_id=oid,
                    user_id="u_demo",
                    status="paid",
                    paid_at=utcnow(),
                    total_cents=7900,
                )
            )
            await db.flush()
            db.add(
                OrderItemRow(
                    order_id=oid, sku="SKU-TEE", name="T恤", quantity=1, unit_price_cents=7900
                )
            )
            await db.commit()
        return oid

    async with httpx.AsyncClient(timeout=35, trust_env=False) as client:
        for url in URLS:
            for _ in range(60):
                try:
                    if (await client.get(url + "/ready")).is_success:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1)
            else:
                raise RuntimeError("API replica not ready")

        async def msg(i, text, **fields):
            r = await client.post(
                URLS[i % 2] + "/chat",
                json={
                    "user_id": "u_demo",
                    "message": text,
                    "idempotency_key": uuid4().hex,
                    **fields,
                },
            )
            r.raise_for_status()
            return r.json()

        oid = await order()
        cards = await asyncio.gather(*(msg(i, "帮我申请整单退款 " + oid) for i in range(2)))
        ids = [x["pending_action"]["action_id"] for x in cards]
        assert ids[0] != ids[1]
        responses = await asyncio.gather(
            *(
                msg(
                    i,
                    "确认",
                    session_id=cards[(i // 2) % 2]["session_id"],
                    confirm_action_id=ids[(i // 2) % 2],
                )
                for i in range(12)
            )
        )
        async with factory() as db:
            row = (await db.scalars(select(RefundRow).where(RefundRow.order_id == oid))).one()
            assert row.amount_cents == 7900
            assert {r["receipt"]["refund_id"] for r in responses} == {row.refund_id}
            audits = await db.scalar(
                select(func.count())
                .select_from(AuditLogRow)
                .where(AuditLogRow.action == "create_refund", AuditLogRow.payload == oid)
            )
            assert audits == 1
        races = []
        for i in range(4):
            order_id = await order()
            card = await msg(i, "帮我取消订单 " + order_id)
            aid = card["pending_action"]["action_id"]
            session = card["session_id"]
            submit = client.post(
                URLS[i % 2] + "/chat",
                json={
                    "user_id": "u_demo",
                    "message": "确认",
                    "session_id": session,
                    "confirm_action_id": aid,
                },
            )
            revoke = client.post(
                URLS[(i + 1) % 2] + "/actions/" + aid + "/revoke", params={"session_id": session}
            )
            if i % 2:
                cancel, done = await asyncio.gather(revoke, submit)
            else:
                done, cancel = await asyncio.gather(submit, revoke)
            async with factory() as db:
                action = await db.get(PendingActionRow, aid)
                state = (await db.get(OrderRow, order_id)).status
                effects = await db.scalar(
                    select(func.count())
                    .select_from(AuditLogRow)
                    .where(AuditLogRow.action == "cancel_order", AuditLogRow.payload == order_id)
                )
                assert (action.status, state, effects) in {
                    ("revoked", "paid", 0),
                    ("completed", "cancelled", 1),
                }
                assert cancel.status_code < 500 and done.status_code < 500
                assert (done.status_code == 200) == (action.status == "completed")
                races.append(action.status)
        print(
            "CONCURRENCY="
            + json.dumps(
                {
                    "instances": 2,
                    "cards": 2,
                    "confirmations": len(responses),
                    "refund_records": 1,
                    "amount_cents": row.amount_cents,
                    "refund_audits": audits,
                    "confirm_revoke_races": races,
                }
            )
        )
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
