"""Independent role, quantity and boundary fixtures for the cited claim checker."""

import pytest

from app.guardrails.scoped_facts import check_scoped_facts
from app.schemas.retrieval import RetrievedChunk


def excerpt(key: str, text: str, heading: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        document_id="store",
        chunk_id=key,
        content=text,
        title="手册",
        score=1.0,
        knowledge_version="k",
        section=heading,
    )


@pytest.mark.parametrize(
    ("a", "b", "ok", "bad"),
    [
        (
            "普通发票在72小时内开具。",
            "专用发票需4个工作日。",
            "开普票要三天。",
            "开专票需要72小时。",
        ),
        ("白银会员享9折。", "黄金会员享8折。", "金卡客户享八折。", "银卡客户也是八折。"),
        (
            "发出期限为3个工作日。",
            "签收时效为7个工作日。",
            "发货需要三个工作日。",
            "发货要等七个工作日。",
        ),
        ("联系客服提供手机号后5位。", "请保护隐私。", "说手机号码末五位。", "说手机号码末三位。"),
        (
            "已付款可以改址，每单允许3次。",
            "连续4次配送失败将退回。",
            "派送失败四次退回。",
            "改收货地址四次。",
        ),
        ("S腰围70、M 80、L 90，单位:cm。", "平铺测量。", "L码腰围九十厘米。", "S码腰围80厘米。"),
        ("商品来自三个及以上仓库。", "分开发货。", "三个仓库。", "四个仓库。"),
        ("每200积分抵5元。", "单日抵现最多30元。", "两百积分抵五元。", "两百积分抵三十元。"),
        (
            "工作日10:00-18:00。",
            "周末12:00-19:00。",
            "周一至周五10:00-18:00。",
            "周末10:00-18:00。",
        ),
        ("上门取件每次限六件。", "仅限同城。", "上门取件限制六件。", "每次可取十件。"),
    ],
)
def test_change_value_without_changing_subject(a, b, ok, bad):
    sources = [excerpt("a", a), excerpt("b", b)]
    report = check_scoped_facts(ok, sources)
    assert report.decision == "matched", report
    report = check_scoped_facts(bad, sources)
    assert report.conflicts, report
    assert report.claims[report.conflicts[0]].evidence[0].version == "k"


def test_matching_user_quote_does_not_validate_rule():
    cited = [excerpt("c", "积分每天抵现上限为80元。")]
    assert (
        check_scoped_facts("您想抵十元。每天上限80元。", cited, query="我想抵10块钱").decision
        == "matched"
    )
    assert check_scoped_facts("您说每天上限10元。", cited, query="上限10元吗").conflicts
    assert check_scoped_facts("每天上限10元。", cited, query="上限10元吗").conflicts


def test_scoped_claims_do_not_infer_policy_or_override_provenance():
    source = excerpt("c", "开专票需要5个工作日。")
    for answer, chunks in [
        ("支持退回", [source]),
        ("5个工作日", []),
        ("5个工作日", [source, source]),
        (
            "5个工作日",
            [source, source.model_copy(update={"chunk_id": "b", "knowledge_version": "k2"})],
        ),
        ("申请" * 4000, [source]),
    ]:
        report = check_scoped_facts(answer, chunks)
        assert not report.claims and report.decision == "abstain"


def test_local_subject_overrides_heading():
    ordinary = excerpt("a", "普通发票为2天。", "增值税专用发票")
    special = excerpt("b", "确认后3个工作日内开具。", "专票")
    assert check_scoped_facts("专票只需两天。", [ordinary, special]).conflicts
    assert (
        check_scoped_facts("需要3个工作日。", [ordinary, special], query="专票要多久？").decision
        == "matched"
    )
