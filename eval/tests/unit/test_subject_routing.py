"""Explicit topic changes and public privacy questions must stay off account tools."""

import pytest

from app.config.settings import Settings
from app.core.task import goals_for
from app.memory.subjects import mentions, policy_memory


def update(text, prior=None, turn=1):
    return policy_memory(
        text,
        goals_for(text),
        prior or {},
        now=1.0 + turn,
        revision=turn,
        settings=Settings(_env_file=None, app_env="testing"),
    )


def test_measurement_switch_discards_service_context():
    first, _, _ = update("上门检测费需要多少钱")
    new, q, _ = update("另外问一下，儿童选码要注意什么？", first, 2)
    assert new["subject"]["key"] == "size" and new["subject_use"] == "explicit"
    assert "维修" not in q
    task, q, _ = update("根据年龄还是身高呢？", new, 3)
    assert task["subject_use"] == "followup"
    assert "尺码" in q and "维修" not in q
    unknown, q, _ = update("另外问下，怎么洗呢？", first, 2)
    assert "subject" not in unknown and "维修" not in q


def test_negative_address_clause_does_not_override_a_new_fee_topic():
    first, _, _ = update("能改收货地址吗")
    second, q, ask = update("我想问岛屿配送的附加费，不用改收货地址了。", first, 2)
    assert not ask and second["subject"]["key"] == "remote" and "改收货地址" not in q
    _, q, _ = update("与偏远那项能叠加吗？", second, 3)
    assert "岛屿" in q
    assert "address" in mentions("买家能改地址吗？")
    assert set(mentions("偏远和改地址的费用分别是？")) == {"remote", "address"}


@pytest.mark.parametrize("query", ["客服核实身份能把手机号都读出来吗", "客服能念出完整电话号码吗"])
def test_verification_is_resolved_to_public_policy(query):
    slots, q, ask = update(query)
    assert not ask and slots["policy_only"] and slots["subject"]["key"] == "privacy"
    assert "允许" in q and "隐私" in q
    for prefix in ("帮我转人工，", "查订单 ORD10001，", "帮我取消订单，"):
        assert not update(prefix + query)[0].get("policy_only")
