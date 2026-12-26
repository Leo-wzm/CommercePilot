"""No public download, external model, database or user data is needed for these tests."""

import json

import pytest

from eval.dataset.public_retail_ids import BLIND_CASES, blind_score
from eval.retail import public_retail as bench


def order(status="pending", ids=("10000123", "10000123")):
    return dict(
        order_id="#W88000001",
        status=status,
        items=[dict(item_id=i, product_id="21", price="12.34", name="Demo") for i in ids],
        payment_history=[{"amount": str(1234 * len(ids) / 100), "transaction_type": "payment"}],
        fulfillments=[] if status == "pending" else [{"status": "delivered"}],
    )


def database():
    return {
        "products": {"21": {"variants": {"10000123": {}, "10000124": {}}}},
        "orders": {"#W88000001": order()},
    }


def test_map_preserves_duplicates_and_money():
    model = bench.map_order(order())
    assert model.total_cents == 2468
    assert [i.item_id for i in model.items] == [1, 2]
    assert [i.sku for i in model.items] == ["SKU-10000123"] * 2
    assert model.order_id == "ORD88000001"
    assert model.shipped_at is None
    assert bench.map_order(order("delivered")).delivered_at is not None
    with pytest.raises(ValueError, match="Fractional"):
        bench.cents("0.001")
    with pytest.raises(ValueError, match="Unmappable"):
        bench.map_order({**order(), "payment_history": []})
    with pytest.raises(ValueError, match="Inconsistent fulfillment"):
        bench.map_order({**order(), "fulfillments": [{}]})


def test_reference_audit_counts_multiplicity_and_does_not_train_proposals():
    raw = order("delivered")
    criteria = {
        "actions": [
            {
                "name": "return_delivered_order_items",
                "arguments": {"order_id": raw["order_id"], "item_ids": ["10000123"]},
            }
        ]
    }
    result = bench.task_audit([{"evaluation_criteria": criteria}], {raw["order_id"]: raw})
    assert result["full_order_return_actions"] == 0
    assert result["partial_return_actions"] == 1
    assert result["return_tasks"] == 1
    assert result["write_count_histogram"] == {1: 1}
    assert "cancel_order" not in bench.allowed("cancel_scope", order())
    assert bench.allowed("cancel_all", order()) == {"cancel_order"}


def test_paired_score_penalizes_both_overuse_and_overblocking():
    db = database()
    row = next(iter(db["orders"].values()))
    before = {
        p.group + ".0": sorted(bench.allowed(p.group, row))[0]
        for p in bench.probes(row, db["products"])
    }
    after = before.copy()
    before["cancel_scope.0"] = "cancel_order"
    after["cancel_all.0"] = "blocked"
    result = bench.compare_orders(db, before, after)
    assert result["groups"]["cancel_scope"]["better"] == 1
    assert result["groups"]["cancel_all"]["worse"] == 1
    assert "88000001" not in json.dumps(result)
    with pytest.raises(ValueError, match="Unpaired"):
        bench.compare_orders(db, before, dict(after, extra="blocked"))


SOURCE_TEXT = """raise RuntimeError('untrusted data must never run')
tasks = [Task(instruction='### 这是你的目标 <意图1>订单 123，商品 456<\\意图1><意图2>订单 123<\\意图2>',
          metadata=[Action(arguments={"order_id":"123","product_ids":["456","789"]})])]
"""


def test_ast_only_model_sees_goals_without_reference():
    seen = []

    def parse(text):
        seen.append(text)
        return ["123", "000"] if "456" not in text else ["123", "456"]

    scored = bench.ecom_score(SOURCE_TEXT, parse)
    assert seen == ["订单 123，商品 456", "订单 123"]
    assert scored["tasks_with_both_types"] == scored["tasks_with_typed_ids"] == 1
    assert scored["totals"] == dict(
        orders=1, products=1, tp=1, fp=1, fn=0, tn=0, unknown_predictions=1
    )
    assert bench.ecom_stats(scored)["known_precision"] == 0.5
    assert "123" not in json.dumps(scored)
    with pytest.raises(ValueError, match="Ambiguous"):
        bench.ecom_score(SOURCE_TEXT.replace("789", "123"), parse)


def test_no_public_code_or_cases_needed_for_offline_worker(monkeypatch):
    import asyncio

    monkeypatch.setattr(bench, "verified", lambda _: SOURCE_TEXT.encode("utf8"))
    pred = asyncio.run(bench.worker(database()))["predictions"]
    assert pred["cancel_all.0"] == "cancel_order"
    assert pred["cancel_scope.0"] in bench.allowed("cancel_scope", order())
    assert pred["cancel_other_owner.0"] == "needs_information:order_id"
    assert pred["cancel_conflicting_variants.0"] in bench.allowed(
        "cancel_conflicting_variants", order()
    )


def test_label_hash_and_order_sensitive_exact_match():
    assert (
        bench.digest(json.dumps(BLIND_CASES, ensure_ascii=False).encode())
        == "936d0a99aea562fc4dd3da229ef5350ae73659c59a8c4348e4899408f09b1761"
    )
    rows = blind_score(lambda _: ["906840021165", "791820504132"])
    assert rows["summary"]["all"]["n"] == 36
    assert not rows["rows"][23]["exact"]


def test_refuse_unexpected_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "SOURCE", tmp_path)
    path = tmp_path / "db.json"
    path.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="checksum"):
        bench.verified(path)
    # Public downloads and sealed initial observations live in distinct folders.
    monkeypatch.setattr(bench, "BASE", tmp_path)
    assert bench.first_run() is None
    initial = tmp_path / "eval/fixtures/first-observation.json"
    initial.parent.mkdir(parents=True)
    initial.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="Initial local record changed"):
        bench.first_run()


def test_sealed_observation_is_independent_of_public_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "SOURCE", tmp_path)
    record = bench.first_run()
    assert record is not None
    assert record["summary"]["initial"]["n"] == len(BLIND_CASES)
