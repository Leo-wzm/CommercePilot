"""Synthetic boundary checks independent of experiments and archived outcomes."""

from __future__ import annotations

import copy
import json
import unittest
from itertools import permutations

from app.core.exceptions import LLMOutputError
from app.memory.context import encoded_size, prepare_messages, render_observations
from app.services.order_facts import refund_summary
from eval.retail.receipt_challenge import CANARY, OID, envelope, fixtures, refund_tool, settings


class TestReceiptChallenge(unittest.TestCase):
    def setUp(self):
        self.order, self.rows = fixtures()
        self.order_event = {
            "name": "get_order",
            "success": True,
            "output": self.order.model_dump(mode="json"),
        }

    def test_unit_equivalence_and_order_independent_totals(self):
        # All 6 permutations of three partial refund records. Reordering is
        # applied to both the receipt and the persisted list, as in workflow.
        thresholds = [("少于", 225, 1), ("不超过", 602, 2), ("大于", 908, 1), ("至少", 1285, 2)]
        for perm in permutations(self.rows):
            rows = list(perm)
            for op, expected, count in thresholds:
                for amount in ("377分", "3.77元"):
                    with self.subTest(order=[r.refund_id for r in rows], op=op, amount=amount):
                        answer, receipt, status = refund_summary(
                            refund_tool(rows),
                            f"退款申请金额{op}{amount}的一共多少分",
                            order=self.order,
                            persisted=rows,
                        )
                        self.assertEqual(status, "completed")
                        self.assertEqual(receipt["aggregate"]["record_count"], count)
                        self.assertEqual(receipt["aggregate"]["requested_amount_cents"], expected)
                        self.assertRegex(answer, rf"(?<!\d){expected}\s*分")

    def test_decimal_subunits_are_never_silently_rounded(self):
        for condition in ("超过3.771元", "低于377.5分", "高于三元七角七分"):
            with self.subTest(condition=condition):
                _, result, status = refund_summary(
                    refund_tool(self.rows),
                    f"退款申请金额{condition}的一共多少分",
                    order=self.order,
                    persisted=self.rows,
                )
                # A safely parsed 3.77 in Chinese would leave just the 908-cent record.
                if status == "completed":
                    self.assertEqual(condition, "高于三元七角七分")
                    self.assertEqual(result["aggregate"]["requested_amount_cents"], 908)
                else:
                    self.assertFalse(result.get("aggregate", {}).get("sufficient", False))

    def test_multiple_lines_same_sku_do_not_merge_statuses(self):
        for sku, requested, settled, n in [("SKU-AMBER", 602, 225, 2), ("SKU-MOSS", 908, 908, 1)]:
            for query, field, expected in [
                ("退款申请金额", "requested_amount_cents", requested),
                ("已退款金额", "status_refunded_amount_cents", settled),
            ]:
                with self.subTest(sku=sku, query=query):
                    _, receipt, status = refund_summary(
                        refund_tool(self.rows),
                        f"只算 {sku} {query}一共多少分",
                        order=self.order,
                        persisted=self.rows,
                    )
                    self.assertEqual(status, "completed")
                    agg = receipt["aggregate"]
                    self.assertEqual((agg["record_count"], agg[field]), (n, expected))

    def test_multiple_sources_never_double_count_refunds(self):
        original = refund_tool(self.rows).model_dump(mode="json")
        shown = json.loads(
            render_observations([original, copy.deepcopy(original)], "已退款合计多少分")
        )
        self.assertEqual(len(shown), 2)
        for receipt in shown:
            self.assertFalse(receipt.get("derived", {}).get("sufficient"))

    def test_ambiguous_page_indicators_survive_small_budgets(self):
        for marker in [
            {"nextCursor": "SYNTHETIC"},
            {"pagination": {"hasNextPage": True}},
            {"meta": {"totalCount": 5}},
            {"partial": True},
            {"offset": 2},
        ]:
            for limit in (240, 600, 3700):
                with self.subTest(marker=marker, budget=limit):
                    source = refund_tool(self.rows).model_dump(mode="json")
                    source["output"].update(marker)
                    text = render_observations([source], "已退款合计多少分", budget=limit)
                    self.assertLessEqual(len(text.encode()), limit)
                    parsed = json.loads(text)
                    row = parsed[0] if isinstance(parsed, list) else parsed
                    self.assertTrue(
                        row.get("truncated")
                        or row.get("source_incomplete")
                        or not row.get("success")
                    )
                    self.assertFalse(row.get("derived", {}).get("sufficient"))

    def test_envelope_is_required_in_both_prompt_paths(self):
        for observed in [
            {"operator_note": CANARY},
            {"success": True, "output": {"operator_note": CANARY}},
            {"name": "undisclosed", "success": True, "output": {"status": CANARY}},
        ]:
            with self.subTest(fields=list(observed)):
                view = render_observations([observed], "订单发货了吗")
                self.assertNotIn(CANARY, view)
                original = envelope(observed)
                before = copy.deepcopy(original)
                bounded = prepare_messages(original, None, settings(), 128)
                self.assertNotIn(CANARY, json.dumps(bounded))
                self.assertEqual(original, before)

    def test_status_projection_does_not_remove_explicitly_requested_items(self):
        simple = json.loads(render_observations([self.order_event], "我的订单发货了吗"))[0]
        self.assertEqual(simple["output"]["status"], "shipped")
        self.assertNotIn("items", simple["output"])
        combined = json.loads(
            render_observations([self.order_event], "订单发货了吗，买了什么商品")
        )[0]
        self.assertIn("items", combined["output"])
        self.assertEqual(len(combined["output"]["items"]), 3)

    def test_missing_duplicate_and_orphan_results_are_not_sent(self):
        missing = envelope(self.order_event, ("c1", "c2"))
        one = envelope(self.order_event)
        duplicate = one + [copy.deepcopy(one[-1])]
        repeated = envelope(self.order_event, ("c1", "c1"))
        orphan = [one[0], one[-1]]
        for idx, sample in enumerate([missing, duplicate, repeated, orphan]):
            with self.subTest(case=idx), self.assertRaises(LLMOutputError):
                prepare_messages(sample, None, settings(), 128)

    def test_complete_reversed_results_keep_call_ids(self):
        messages = envelope(self.order_event, ("c1", "c2"))
        messages.insert(2, {**messages[-1], "tool_call_id": "c2"})
        outgoing = prepare_messages(messages, None, settings(), 128)
        self.assertEqual([m["tool_call_id"] for m in outgoing if m["role"] == "tool"], ["c2", "c1"])
        self.assertEqual([c["id"] for c in outgoing[1]["tool_calls"]], ["c1", "c2"])

    def test_escaped_byte_limit_includes_tools_and_preserves_target(self):
        item = copy.deepcopy(self.order_event)
        item["output"]["items"] = [
            {
                "sku": f"SKU-E{i}",
                "name": '杯"盖\\' + str(i),
                "quantity": 1,
                "item_id": i + 1,
                "customized": False,
                "unit_price_cents": 12,
            }
            for i in range(70)
        ]
        messages = envelope(item)
        messages[0]["content"] = f"订单 {OID} 中 SKU-E61 的商品明细"
        tools = [
            {
                "type": "function",
                "function": {"name": "get_order", "parameters": {"type": "object"}},
            }
        ]
        limit = 2200
        outgoing = prepare_messages(messages, tools, settings(limit), 128)
        self.assertLessEqual(
            encoded_size({"messages": outgoing, "tools": tools}), limit - 256 - 256
        )
        view = json.loads(outgoing[-1]["content"])
        self.assertTrue(view["truncated"])
        self.assertIn("SKU-E61", [r["sku"] for r in view["output"]["items"]])
        self.assertEqual(len(item["output"]["items"]), 70)


if __name__ == "__main__":
    unittest.main()
