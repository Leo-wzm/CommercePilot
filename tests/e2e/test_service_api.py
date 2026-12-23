"""HTTP contracts for bearer identity, action scope and operator transitions."""

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app
from app.services.seed import seed_demo_data

BASE = "/api/v1"
STAFF = {"x-admin-token": "mock-desk"}
BUYER = {"Authorization": "Bearer demo-buyer"}


@pytest.fixture
def client(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "rules.md").write_text("# 退货规则\n七天内退货。", encoding="utf8")
    settings = Settings(
        _env_file=None,
        app_env="testing",
        database_url=f"sqlite+aiosqlite:///{(tmp_path/'api.db').as_posix()}",
        customer_tokens={"u_demo": "demo-buyer", "u_other": "other-buyer"},
        admin_api_token="mock-desk",
        knowledge_dir=str(knowledge),
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
    )
    with TestClient(create_app(settings)) as c:

        async def seed():
            async with c.app.state.container.session_factory() as db:
                await seed_demo_data(db)
                await db.commit()

        c.portal.call(seed)
        yield c


def chat(c, text, **fields):
    response = c.post(
        BASE + "/chat", headers=BUYER, json={"message": text, "user_id": "u_other", **fields}
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_ticket_ownership_and_claim(client):
    assert (
        client.post(
            BASE + "/chat", json={"message": "查订单ORD10003", "user_id": "u_demo"}
        ).status_code
        == 401
    )
    data = chat(client, "ORD10003转人工")
    sid = data["session_id"]
    query = BASE + f"/cases/{data['case_id']}?session_id={sid}"
    assert client.get(query, headers={"Authorization": "Bearer other-buyer"}).status_code >= 400
    ticket = client.get(query, headers=BUYER).json()
    assert ticket["status"] == "registered"
    url = BASE + "/admin/tickets"
    assert client.get(url).status_code == 401
    assert len(client.get(url, headers=STAFF).json()) == 1
    url += "/" + ticket["ticket_id"]
    assert (
        client.post(url, headers=STAFF, json={"operator": "first", "result": "done"}).status_code
        >= 400
    )
    assert client.post(url, headers=STAFF, json={"operator": "first"}).json()["status"] == "claimed"
    assert client.post(url, headers=STAFF, json={"operator": "second"}).status_code >= 400
    assert (
        client.post(url, headers=STAFF, json={"operator": "first", "result": "done"}).json()[
            "status"
        ]
        == "resolved"
    )
    assert client.get(query, headers=BUYER).json()["result"] == "done"


def test_revoke_scope_and_replay(client):
    card = chat(client, "帮我取消订单ORD10003", idempotency_key="same-client-turn")
    action = card["pending_action"]["action_id"]
    url = BASE + "/actions/" + action
    query = "?session_id=" + card["session_id"]
    assert client.post(url + "/revoke?session_id=other", headers=BUYER).status_code >= 400
    assert client.get(url + query, headers=BUYER).json()["status"] == "pending"
    assert client.post(url + "/revoke" + query, headers=BUYER).json()["status"] == "revoked"
    assert not chat(client, "帮我取消订单ORD10003", idempotency_key="same-client-turn")[
        "pending_action"
    ]
    assert (
        client.get(BASE + "/cases/" + card["case_id"] + query, headers=BUYER).json()["stage"]
        == "revoked"
    )


def test_proof_requires_authorized_operator(client):
    case = chat(client, "ORD10002 定制杯印错了，帮我退货")
    url = BASE + "/admin/cases/" + case["case_id"] + "/evidence"
    body = {"user_id": "u_demo", "reference": "checked-ref"}
    assert client.post(url, json=body, headers=BUYER).status_code == 401
    assert client.post(url, json=body, headers=STAFF).json()["verified"]
    assert chat(client, "帮我提交", session_id=case["session_id"])["pending_action"]
