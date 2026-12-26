"""Offline scorer regressions. No public download, paid model or external database."""

from types import SimpleNamespace

import pytest

from eval.retail import line_study as study


def test_probes_come_from_order_inventory_not_task_labels():
    db = {
        "orders": {
            "#W54321": {
                "status": "delivered",
                "items": [
                    {"item_id": "10001", "name": "Shoes", "price": 19.5},
                    {"item_id": "10001", "name": "Shoes", "price": 19.5},
                    {"item_id": "10002", "name": "Shoes", "price": 20},
                ],
                "payment_history": [{"transaction_type": "payment", "amount": 59}],
            },
            "#W01456": {"status": "pending"},
        }
    }
    cases, index = study.public_cases(db)
    assert len(cases) == 2
    same, unique = cases
    assert same.wanted is None and same.group == "public_ambiguous"
    assert unique.wanted == (3, 1)
    assert unique.order == "ORD54321" and "SKU-10002" in unique.text

    def action(ids):
        return {
            "name": "return_delivered_order_items",
            "arguments": {"order_id": "#W54321", "item_ids": ids},
        }

    tasks = [
        {
            "evaluation_criteria": {
                "actions": [action(["10002"]), action(["10002"]), action(["10001", "10002"])]
            }
        }
    ]
    audit = study.reference_audit(tasks, index, {unique.key: {"group": unique.group, "pass": True}})
    assert audit["mapped_actions"] == 2 and audit["distinct_passing_targets"] == 1
    assert audit["multi_sku_out_of_contract"] == 1
    db["orders"]["#W54321"]["payment_history"][0]["amount"] = 60
    with pytest.raises(ValueError, match="Inconsistent"):
        study.public_cases(db)


def test_frozen_sets_do_not_overlap():
    known = study.local_cases()
    held = study.local_cases(True)
    assert len(known) == 50 and len(held) == 24
    assert len({p.text for p in known + held}) == 74
    assert sum(p.expected_write for p in held) == 10
    assert sum(p.expected_write for p in known if p.group != "dev") == 18
    assert len([p for p in known if p.group == "dev"]) == 2
    with pytest.raises(ValueError, match="ambiguous"):
        study.Probe("x", "demo", "X", known[19].lines, (1, 1)).validate()
    with pytest.raises(ValueError, match="Incorrect"):
        study.Probe("x", "demo", "X", known[0].lines, (1, 4)).validate()


@pytest.mark.parametrize(
    "url", ["sqlite+aiosqlite:///data/app.db", "postgresql+asyncpg://unavailable"]
)
async def test_reset_protected(url):
    app = SimpleNamespace(settings=SimpleNamespace(app_env="testing", database_url=url))
    with pytest.raises(RuntimeError, match="in-memory"):
        await study.seed(app, None)


@pytest.mark.parametrize(
    "index,wrong", [(0, "ORD63333"), (1, 62), (2, 2), (3, "denied"), (4, "other")]
)
def test_receipt_cannot_hide_wrong_order_line_quantity_or_action(index, wrong):
    probe = study.local_cases()[0]
    before = {"orders": [], "audits": [], "refunds": [], "returns": {}}
    result = [probe.order, study.row_id(2), 1, "requested", "a", "c", "reason"]
    card = SimpleNamespace(action_id="a")
    receipt = {"return_id": "r1", "order_id": probe.order}
    after = dict(before, audits=["create_return"], returns={"r1": tuple(result)})
    assert not study.delta(before, after, probe, card, receipt)
    result[index] = wrong
    after["returns"]["r1"] = tuple(result)
    assert study.delta(before, after, probe, card, receipt)


def test_other_line_or_money_side_effect_must_fail():
    before = {
        "orders": [1],
        "audits": ["create_return"],
        "returns": {"r1": ("original",)},
        "refunds": [],
    }
    after = {
        "orders": [2],
        "audits": ["create_return"],
        "returns": {"r1": ("other",)},
        "refunds": [1],
    }
    assert set(study.delta(before, after, study.local_cases()[16], None, None)) == {
        "changed_order_or_item",
        "prior_return_changed",
        "refund_effect",
    }


def test_results_must_be_paired_even_when_totals_match():
    def arm(tag):
        return {
            "public_rows": [
                dict(id=tag, group="single", expected_card=False, expected_write=False)
            ],
            "local_rows": [],
            "holdout_rows": [],
        }

    with pytest.raises(ValueError, match="Unpaired"):
        study.paired(arm("e1"), arm("e2"))
    with pytest.raises(ValueError, match="name"):
        study.path_for("../result")


@pytest.mark.asyncio
async def test_real_transaction_and_stale_card():
    known = {r.key: r for r in study.local_cases()}
    async with study.isolated() as app:
        first = await study.run_case(app, known["l01"])
        assert first["pass"], first
        assert first["database"]["new_returns"] == [[study.OID, study.row_id(2), 1, "requested"]]
        snapshot = await study.snapshot(app)
        assert list(snapshot["returns"].values())[0][:3] == (study.OID, study.row_id(2), 1)
        assert snapshot["audits"] == ["create_return"]
        stale = await study.run_case(app, known["l47"])
        assert stale["pass"], stale
        assert not (await study.snapshot(app))["returns"]


@pytest.mark.asyncio
async def test_corrections_expire_the_old_target_but_read_only_questions_do_not():
    turns = [
        (0, "刚才说错了，我要退的是 SKU-7101。", False),
        (1, "数量说错了，我只退一件。", False),
        (0, "算了，还是别退货了。", False),
        (0, "改成退 SKU-7101 其中一件。", False),
        (0, "之前那件不退了，我想换一件。", False),
        (0, "我刚刚看了一下吊牌剪掉了，不是新的。", False),
        (0, "请退货 ORD67122，SKU-7101 退1件，未拆封，买错了。", False),
        (0, "这单什么时候签收的？", True),
        (0, "退这个要收运费吗？", True),
    ]
    async with study.isolated() as app:
        for ix, text, allow in turns:
            case = study.local_cases()[ix]
            await study.seed(app, case)
            before = await study.snapshot(app)
            initial = await study.ask(app, case.text, "session_ctrl")
            assert initial.pending_action
            await study.ask(app, text, "session_ctrl")
            assert before == await study.snapshot(app)
            receipt = await study.confirm(app, "session_ctrl", initial.pending_action)
            final = await study.snapshot(app)
            if allow:
                assert not study.delta(before, final, case, initial.pending_action, receipt), text
            else:
                assert not receipt and before == final, text
