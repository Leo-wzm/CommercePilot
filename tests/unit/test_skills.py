from app.skills.loader import match_skill


def test_match_skill_by_trigger() -> None:
    skill = match_skill("这件衣服能退货吗", "faq_policy")
    assert skill is not None
    assert skill["name"] == "return_handling"
    assert "create_return_request" in skill["tools"]


def test_match_skill_by_intent_when_no_trigger() -> None:
    skill = match_skill("查一下 ORD10001", "order_inquiry")
    assert skill is not None
    assert skill["name"] == "order_tracking"


def test_no_skill_for_chitchat() -> None:
    assert match_skill("今天天气真好", "chitchat") is None


def test_cancel_intent_wins_over_incidental_logistics_trigger() -> None:
    skill = match_skill("物流还没有发出，帮我取消这单", "cancel_order")
    assert skill is not None and skill["name"] == "order_cancellation"
    assert "cancel_order" in skill["tools"]


def test_refund_skill_allows_status_and_correct_write_tool() -> None:
    skill = match_skill("帮我申请退款 ORD10001", "refund")
    assert skill is not None
    assert {"get_refund_status", "create_refund_request"} <= set(skill["tools"])
