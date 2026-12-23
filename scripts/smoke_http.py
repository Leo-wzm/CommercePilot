"""HTTP smoke test against a fresh seeded demo deployment (mutates ORD10003)."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--second-url", help="Optional second replica using the same PostgreSQL DB")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    def call(path, payload=None, target=None):
        request = Request(
            (target or base).rstrip("/") + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=60) as response:
            return json.load(response)

    assert call("/api/v1/health")["status"] == "ok"
    with urlopen(base + "/", timeout=10) as response:
        assert b'<div id="root">' in response.read()
    first = call("/api/v1/chat", {"message": "查订单 ORD10003", "user_id": "u_demo"})
    session = first["session_id"]

    def chat(message, **extra):
        return call(
            "/api/v1/chat",
            {"message": message, "user_id": "u_demo", "session_id": session, **extra},
        )

    proposal = chat("那帮我取消这单")["pending_action"]
    assert proposal["arguments"] == {"order_id": "ORD10003"}
    assert proposal["expires_at"]
    result = chat("确认执行", confirm_action_id=proposal["action_id"])
    assert "已取消" in result["answer"], result
    retried = chat("确认执行", confirm_action_id=proposal["action_id"])
    assert retried["answer"] == result["answer"]
    if args.second_url:

        def confirm_again(index):
            return call(
                "/api/v1/chat",
                {
                    "message": "确认执行",
                    "user_id": "u_demo",
                    "session_id": session,
                    "confirm_action_id": proposal["action_id"],
                },
                target=base if index % 2 else args.second_url,
            )

        with ThreadPoolExecutor(max_workers=6) as workers:
            assert all(
                r["answer"] == result["answer"] for r in workers.map(confirm_again, range(12))
            )
    policy = chat("普通商品退货政策是什么")
    citation = policy["citations"][0]
    original = call(
        f"/api/v1/knowledge/citations/{citation['chunk_id']}?knowledge_version={citation['knowledge_version']}"
    )
    assert original["status"] == "current" and original["content"]
    print(
        "PASS: frontend, health, conversation, confirmation, idempotent retry, versioned citation"
    )


if __name__ == "__main__":
    main()
