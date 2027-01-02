"""Exercise the shared decision loop without a simulator or model host."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexharness"))
import client


class DecisionBudgetTests(unittest.TestCase):
    def setUp(self):
        self.c = client.Client("http://127.0.0.1:8000", "fixture", max_attempts=3)
        self.c.started = True
        self.adapter = Mock(episode=0)
        self.adapter.cameras.return_value = ({}, [])
        self.adapter.feedback.return_value = None
        self.adapter.fields.return_value = {"note"}
        self.adapter.hold.return_value = [0.0]
        self.adapter.decode.return_value = [1.0]
        self.state = {"time_left_s": 1.0}
        bad = dict(turn=0, arguments={"steps": 0, "expect_touch": {"left": "no", "right": "no"}})
        good = dict(turn=1, arguments=dict(bad["arguments"], steps=2, note="retry"),
                    seconds=0, usage={}, analysis_calls=0)
        self.c.post = Mock(side_effect=[bad, {}, good])  # /act, rejection /result, possible retry

    def test_rejection_spends_last_decision(self):
        self.c.decisions = client.MAX_DECISIONS - 1
        goal, steps, _ = self.c.decide(self.adapter, self.state)
        self.assertEqual(self.c.decisions, client.MAX_DECISIONS)
        self.assertEqual((goal, steps), ([0.0], client.HELD_STEPS))
        self.assertEqual([c.args[0] for c in self.c.post.call_args_list], ["/act", "/result"])
        self.assertFalse(self.c.post.call_args.args[1]["accepted"])
        self.adapter.decode.assert_not_called()

    def test_last_decision_can_still_correct_a_rejection(self):
        self.c.decisions = client.MAX_DECISIONS - 2
        goal, steps, _ = self.c.decide(self.adapter, self.state)
        self.assertEqual((goal, steps), ([1.0], 2))
        self.assertEqual(self.c.decisions, client.MAX_DECISIONS)
        self.adapter.cameras.assert_called_once_with()
        self.assertEqual(self.c.max_attempts, 3)
