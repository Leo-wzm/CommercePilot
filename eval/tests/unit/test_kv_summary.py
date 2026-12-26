"""Regression checks using the local sanitized archive, without model access."""

import copy
import json
import unittest

from eval.models import kv_summary as kv


class TestQwenArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((kv.REPORT / "measurements.json").read_text("utf-8"))
        cls.result = kv.verify()

    def test_source_manifest_and_privacy(self):
        self.assertEqual(kv.digest(kv.encode(self.data)), kv.MEASUREMENTS_SHA)
        self.assertEqual(self.data["source_sha256"], kv.FILES)
        for name in ("raw", "query", "messages", "arguments", "tools", "eligible_first"):
            self.assertNotIn(f'"{name}":', kv.encode(self.data).decode())

    def test_distinguish_eligible_calls_and_stop_only(self):
        arms = self.result["selection"]["blind"]["arms"]
        self.assertEqual(arms["guided"]["ok"], 40)
        self.assertEqual(arms["guided_late"]["ok"], 40)
        for name, stop, calls, single in [("guided", 1, 39, 17), ("guided_late", 2, 38, 15)]:
            groups = arms[name]["by_slice"]
            self.assertEqual(groups["stop_only"]["n"], 5)
            self.assertEqual(groups["stop_only"]["ok"], stop)
            self.assertEqual(groups["call_required"]["n"], 40)
            self.assertEqual(groups["call_required"]["ok"], calls)
            self.assertEqual(groups["required"]["ok"], single)
            self.assertEqual(groups["multiple_eligible"]["n"], 23)
        self.assertEqual(arms["baseline"]["tokens"] - arms["guided"]["tokens"], 8631)
        pair = self.result["selection"]["blind"]["paired"]["baseline_to_guided"]
        self.assertEqual((len(pair["improved"]), len(pair["regressed"]), pair["tied"]), (5, 2, 38))
        self.assertEqual(pair["exact_two_sided_p"], 0.453125)

    def test_preserve_replay_negative_script_denominator(self):
        arms = self.result["selection"]["development"]["arms"]
        self.assertEqual(arms["current"]["ok"], 29)
        self.assertEqual(arms["guided"]["ok"], 32)
        self.assertEqual(arms["current"]["by_slice"]["original_negative_script"]["n"], 9)
        self.assertEqual(arms["current"]["by_slice"]["ambiguous"]["n"], 16)
        self.assertEqual(arms["current"]["by_slice"]["required"]["n"], 7)

    def test_timing_units_and_unmatched_skill(self):
        groups = self.result["prefill"]
        for group, count in {
            "all": 12,
            "same": 6,
            "cross": 6,
            "named_same": 3,
            "named_cross": 3,
            "no_match": 3,
            "one_unmatched": 3,
        }.items():
            self.assertEqual(set(groups[group]), set(kv.TIMED))
            for entry in groups[group].values():
                self.assertEqual((entry["pairs"], entry["n"]), (count, 3 * count))
                self.assertEqual(entry["same_next_token"], entry["n"])
        late = groups["all"]["skill_after_tools"]
        self.assertEqual(late["speedup"], 2.107)
        self.assertEqual(late["build_plus_one_ms"], 3666.65)
        self.assertGreater(late["build_plus_one_ms"], late["full_ms"])
        self.assertLess(late["build_plus_two_mean_ms"], late["full_ms"])
        self.assertGreater(late["max_logit_delta"], 0)
        self.assertEqual(kv.detail("none", "none"), "no_match")
        self.assertEqual(kv.detail("none", "tracking"), "one_unmatched")

    def test_build_is_paid_once_and_ratio_uses_totals(self):
        self.assertEqual(kv.break_even(8, 5, 6), 3)
        self.assertIsNone(kv.break_even(4, 5, 2))
        template = self.data["prefill"]["rows"][0]
        rows = [
            {
                **template,
                "from": key,
                "full": {"ms": cold},
                "reuse": {"ms": warm, "clone_ms": 1},
                "initial_fill_ms": 6,
            }
            for key, cold, warm in [("a", 20, 5), ("b", 10, 10)]
        ]
        row = kv.timing(rows)
        self.assertEqual(row["speedup"], 2)
        self.assertEqual(row["build_plus_two_mean_ms"], 10.5)

    def test_inconsistent_or_missing_measurements_are_rejected(self):
        raw = self.data["prefill"]
        for key in ("repeat", "shared", "initial_fill_ms", "tokens", "group", "layout"):
            with self.subTest(field=key):
                current = copy.deepcopy(raw)
                first = current["rows"][0]
                first[key] = "invalid" if isinstance(first[key], str) else first[key] + 1
                with self.assertRaises(ValueError):
                    kv.kv(current, self.data["development"])
        with self.assertRaisesRegex(ValueError, "Missing timing"):
            kv.kv({**raw, "rows": raw["rows"][:-1]}, self.data["development"])

    def test_grader_preserves_only_the_measured_first_step(self):
        fn = {"name": "lookup", "parameters": {"properties": {"key": {}}, "required": ["key"]}}
        case = {
            "allow_stop": False,
            "arguments": {"key": "A"},
            "eligible_first": ["lookup"],
            "variants": {"current": {"tools": [{"function": fn}]}},
        }

        def response(arguments, name="lookup"):
            return (
                "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"
            )

        good = response({"key": "A"})
        for text, status in [
            (good, "matched"),
            (good + good, "multiple"),
            ("{", "invalid"),
            (response({"key": "B"}), "object"),
            (response({}), "missing"),
            (response({"extra": 1}), "unexpected_fields"),
            (response({}, "other"), "not_disclosed"),
        ]:
            self.assertEqual(kv.classify(text, case, "guided"), (status, status == "matched"))
        self.assertEqual(kv.classify("请核对信息", case, "guided"), ("stop", False))
        self.assertEqual(
            kv.classify("请核对信息", {**case, "allow_stop": True}, "guided"), ("stop", True)
        )


if __name__ == "__main__":
    unittest.main()
