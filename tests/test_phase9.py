import unittest

from src.phase9 import RULE, selection


def candidate(f1, latency, size):
    return {"accuracy": {"realwaste": {"mean": f1}}, "cpu_primary_p95_ms": latency,
            "weights_bytes": size}


class SelectionTests(unittest.TestCase):
    def test_limits_inclusive_and_filter_before_ranking(self):
        trace = selection({"excluded": candidate(.999, 100.001, 1),
                           "fast": candidate(.77, 20, 10),
                           "small": candidate(.76, 21, 5),
                           "over_tolerance": candidate(.77, 21.001, 1),
                           "at_limit": candidate(.75999, 100, 1)}, 100, RULE)
        self.assertEqual(trace["excluded_by_latency"], ["excluded"])
        self.assertIn("at_limit", trace["eligible_ranked_by_realwaste_f1"])
        self.assertEqual(trace["accuracy_shortlist_by_latency"], ["fast", "small", "over_tolerance"])
        self.assertEqual(trace["weights_tiebreak_pool"], ["fast", "small"])
        self.assertEqual(trace["selected"], "small")

    def test_equal_storage_keeps_the_faster_candidate(self):
        trace = selection({"slower": candidate(.78, 20.1, 10), "fast": candidate(.779, 20, 10)}, 100, RULE)
        self.assertEqual(trace["selected"], "fast")

    def test_empty_and_exact_tie(self):
        self.assertIsNone(selection({"slow": candidate(.9, 101, 1)}, 100, RULE)["selected"])
        with self.assertRaisesRegex(ValueError, "tie"):
            selection({"a": candidate(.9, 20, 1), "b": candidate(.9, 20, 1)}, 100, RULE)


if __name__ == "__main__":
    unittest.main()
