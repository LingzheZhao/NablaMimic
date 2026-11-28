"""The trainer's log rows: an unchecked diagnostic that is not finite is written as null (torch_train.finite_or_null);
no GPU."""
import importlib.util
import json
import math
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch backend is not installed")

import torch

from nablamimic import torch_nets as nets
from nablamimic.torch_train import finite_or_null


class LogRowTest(unittest.TestCase):
    def test_a_cotangent_row_of_infinite_norm_makes_the_clip_s_removed_share_nan(self):
        """The per-row cotangent clip's second statistic (the share of the cotangent norm removed, logged in
        clip_stats) is NaN when one row's norm is infinite, while the clipped cotangent's other rows and the first
        statistic stay finite."""
        gradient = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [math.inf, 0.0]])
        clipped, statistics = nets.clip_cotangent(gradient, 3.0)
        self.assertTrue(math.isfinite(float(statistics[0])))
        self.assertTrue(math.isnan(float(statistics[1])))
        self.assertTrue(bool(torch.isfinite(clipped[:3]).all()))
        finite = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [100.0, 0.0]])
        self.assertTrue(bool(torch.isfinite(nets.clip_cotangent(finite, 3.0)[1]).all()))

    def test_non_finite_values_are_written_as_null_at_any_depth(self):
        row = dict(completed_updates=483, regression_loss=0.00095, clip_stats=[0.13, float("nan")],
                   target_stats=(0.1, float("inf"), 0.0, 0.0), memory=dict(peak=1, share=float("-inf")),
                   recovery_switch_yaw_mean_rad=None, label="text", flag=True)
        written = finite_or_null(row)
        self.assertEqual(written, dict(completed_updates=483, regression_loss=0.00095, clip_stats=[0.13, None],
                                       target_stats=[0.1, None, 0.0, 0.0], memory=dict(peak=1, share=None),
                                       recovery_switch_yaw_mean_rad=None, label="text", flag=True))
        json.dumps(written, allow_nan=False)
        with self.assertRaises(ValueError):
            json.dumps(row, allow_nan=False)
        finite = dict(a=1.5, b=[2, 3.0], c=dict(d=-0.0))
        self.assertEqual(finite_or_null(finite), dict(a=1.5, b=[2, 3.0], c=dict(d=-0.0)))


if __name__ == "__main__":
    unittest.main()
